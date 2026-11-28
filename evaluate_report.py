"""Baseline evaluation report (Q1c): per-class accuracy, confusion matrix, most frequent
confusions and loss / accuracy curves.

Called at the end of train.py, or run on its own on any checkpoint:
    python evaluate_report.py --ckpt checkpoints/final.pth --history checkpoints/history.json
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

from dataloader import get_cifar10, CIFAR10_CLASSES
from model import MobileNetV2


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    preds, targets = [], []
    for x, y in loader:
        preds.append(model(x.to(device)).argmax(dim=1).cpu())
        targets.append(y)
    return torch.cat(preds), torch.cat(targets)


def confusion_matrix(preds, targets, num_classes=10):
    cm = torch.zeros(num_classes, num_classes, dtype=torch.long)
    for t, p in zip(targets.tolist(), preds.tolist()):
        cm[t, p] += 1
    return cm


def plot_confusion(cm, path):
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks(range(10))
    ax.set_xticklabels(CIFAR10_CLASSES, rotation=45, ha='right')
    ax.set_yticks(range(10))
    ax.set_yticklabels(CIFAR10_CLASSES)
    ax.set(xlabel='predicted', ylabel='true', title='Confusion matrix (CIFAR-10 test set)')
    for i in range(10):
        for j in range(10):
            ax.text(j, i, int(cm[i, j]), ha='center', va='center', fontsize=7,
                    color='white' if cm[i, j] > cm.max() / 2 else 'black')
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_curves(history, path):
    ep = [h['epoch'] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, [h['train_loss'] for h in history], label='train (label-smoothed CE)')
    ax[0].plot(ep, [h['test_loss'] for h in history], label='test (label-smoothed CE)')
    ax[0].set(xlabel='epoch', ylabel='label-smoothed cross-entropy (eps=0.1)', title='Loss')
    ax[1].plot(ep, [h['train_acc'] for h in history], label='train (augmented)')
    ax[1].plot(ep, [h['test_acc'] for h in history], label='test')
    ax[1].set(xlabel='epoch', ylabel='top-1 accuracy (%)', title='Accuracy')
    for a in ax:
        a.grid(alpha=0.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_report(model, test_loader, device, out_dir, history=None):
    os.makedirs(out_dir, exist_ok=True)
    preds, targets = collect_predictions(model, test_loader, device)
    cm = confusion_matrix(preds, targets)
    acc = 100.0 * cm.diag().sum().item() / cm.sum().item()
    per_class = {c: 100.0 * cm[i, i].item() / max(1, cm[i].sum().item())
                 for i, c in enumerate(CIFAR10_CLASSES)}

    off = cm.clone()
    off.fill_diagonal_(0)
    pairs = sorted(((int(off[i, j]), CIFAR10_CLASSES[i], CIFAR10_CLASSES[j])
                    for i in range(10) for j in range(10) if i != j), reverse=True)[:5]
    n_errors = int(off.sum())

    plot_confusion(cm, os.path.join(out_dir, 'confusion_matrix.png'))
    if history:
        plot_curves(history, os.path.join(out_dir, 'curves.png'))
    metrics = {'test_acc': acc, 'num_errors': n_errors, 'per_class_acc': per_class,
               'top_confusions': [{'count': n, 'true': t, 'predicted': p} for n, t, p in pairs]}
    with open(os.path.join(out_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f'Test top-1: {acc:.2f}%  ({n_errors} errors)')
    print('Per-class accuracy: ' + ', '.join(f'{k} {v:.1f}' for k, v in per_class.items()))
    print('Top confusions (true -> predicted): ' +
          ', '.join(f'{t}->{p} {n}' for n, t, p in pairs))
    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', default='./checkpoints/final.pth')
    parser.add_argument('--history', default='', help='history.json for the curves figure (optional)')
    parser.add_argument('--out_dir', default='./checkpoints')
    parser.add_argument('--data_dir', default='./data')
    parser.add_argument('--num_workers', type=int, default=2)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = MobileNetV2(num_classes=10)
    model.load_state_dict(torch.load(args.ckpt, map_location='cpu'))
    model.to(device)
    _, test_loader = get_cifar10(128, args.num_workers, args.data_dir)
    hist = json.load(open(args.history)) if args.history else None
    make_report(model, test_loader, device, args.out_dir, hist)