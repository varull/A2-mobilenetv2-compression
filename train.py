import argparse
import json
import math
import os
import torch
import torch.nn as nn

from dataloader import get_cifar10
from model import MobileNetV2
from utils import set_seed, evaluate_with_loss


def get_args():
    parser = argparse.ArgumentParser(description='Train MobileNetV2 on CIFAR-10')
    parser.add_argument('--epochs', type=int, default=250)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=0.1)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--warmup_epochs', type=int, default=5)
    parser.add_argument('--label_smoothing', type=float, default=0.1)
    parser.add_argument('--width_mult', type=float, default=1.0)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--data_dir', type=str, default='./data')
    parser.add_argument('--save_dir', type=str, default='./checkpoints')
    parser.add_argument('--resume', action='store_true', help='continue from save_dir/last.pth')
    parser.add_argument('--limit_batches', type=int, default=0,
                        help='only use this many batches per epoch (0 = all). For quick tests.')
    parser.add_argument('--no_wandb', action='store_true', help='turn off wandb logging')
    return parser.parse_args()

#Learning Rate Multiplier
def make_lr_lambda(steps_per_epoch, warmup_epochs, total_epochs):
    warmup_steps = steps_per_epoch * warmup_epochs
    total_steps = steps_per_epoch * total_epochs

    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return f


def split_param_groups(model, weight_decay):
    decay, no_decay = [], []
    for p in model.parameters():
        (decay if p.dim() > 1 else no_decay).append(p)
    return [{'params': decay, 'weight_decay': weight_decay},
            {'params': no_decay, 'weight_decay': 0.0}]


def train_one_epoch(model, loader, criterion, optimizer, scheduler, device, limit_batches=0):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for i, (inputs, targets) in enumerate(loader):
        if limit_batches and i >= limit_batches:
            break
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()       # clear gradients
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        scheduler.step()        # per iteration

        total_loss += loss.item() * targets.size(0)
        correct += (outputs.argmax(dim=1) == targets).sum().item()
        total += targets.size(0)
    return total_loss / total, 100.0 * correct / total


def main():
    args = get_args()
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('device:', device)
    os.makedirs(args.save_dir, exist_ok=True)

    train_loader, test_loader = get_cifar10(args.batch_size, args.num_workers, args.data_dir)

    model = MobileNetV2(num_classes=10, width_mult=args.width_mult, dropout=args.dropout).to(device)
    print(f'parameters: {sum(p.numel() for p in model.parameters()):,}')

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.SGD(split_param_groups(model, args.weight_decay), lr=args.lr,
                                momentum=0.9, nesterov=True)
    steps_per_epoch = args.limit_batches if args.limit_batches else len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, make_lr_lambda(steps_per_epoch, args.warmup_epochs, args.epochs))

    start_epoch = 0
    history = []
    last_path = os.path.join(args.save_dir, 'last.pth')
    final_path = os.path.join(args.save_dir, 'final.pth')
    history_path = os.path.join(args.save_dir, 'history.json')

    if args.resume and os.path.exists(last_path):
        ckpt = torch.load(last_path, map_location=device)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        start_epoch = ckpt['epoch'] + 1
        if os.path.exists(history_path):
            with open(history_path) as f:
                history = json.load(f)[:start_epoch]
        print(f'resumed from epoch {start_epoch}')

    use_wandb = not args.no_wandb
    if use_wandb:
        import wandb
        wandb.init(project='mobilenetv2-cifar10', job_type='train', config=vars(args),
                   resume='allow', id=ckpt_run_id(args.save_dir))

    for epoch in range(start_epoch, args.epochs):
        lr = optimizer.param_groups[0]['lr']
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer,
                                                scheduler, device, args.limit_batches)
        test_loss, test_acc = evaluate_with_loss(model, test_loader, criterion, device)

        print(f'Epoch {epoch + 1:3d}/{args.epochs} | lr {lr:.4f} | '
              f'train loss {train_loss:.4f} acc {train_acc:.2f}% | '
              f'test loss {test_loss:.4f} acc {test_acc:.2f}%')

        record = {'epoch': epoch + 1, 'lr': lr, 'train_loss': train_loss, 'train_acc': train_acc,
                  'test_loss': test_loss, 'test_acc': test_acc}
        history.append(record)
        with open(history_path, 'w') as f:
            json.dump(history, f)
        if use_wandb:
            wandb.log(record)

        torch.save({'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'epoch': epoch}, last_path)

    torch.save(model.state_dict(), final_path)
    final_acc = history[-1]['test_acc']
    print(f'Final test accuracy (last epoch): {final_acc:.2f}%  (saved to {final_path})')

    from evaluate_report import make_report
    make_report(model, test_loader, device, args.save_dir, history)

    if use_wandb:
        wandb.summary['final_test_acc'] = final_acc
        wandb.finish()


def ckpt_run_id(save_dir):
    id_file = os.path.join(save_dir, 'wandb_run_id.txt')
    if os.path.exists(id_file):
        with open(id_file) as f:
            return f.read().strip()
    import wandb
    run_id = wandb.util.generate_id()
    with open(id_file, 'w') as f:
        f.write(run_id)
    return run_id


if __name__ == '__main__':
    main()