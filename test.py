"""
Compress a trained MobileNetV2 and evaluate it.

Examples:
  python test.py --weight_quant_bits 8 --activation_quant_bits 8
  python test.py --w_bits 4 --a_bits 8 --qat_epochs 8
  python test.py --mixed_precision 1 --mp_target 3 --a_bits 8 --qat_epochs 8
"""
import argparse
import copy
import math
import torch
import torch.nn.functional as F

from dataloader import get_cifar10, get_calibration_loader
from model import MobileNetV2
from utils import set_seed, evaluate
from quantize import (fold_bn, swap_to_quant_modules, calibrate, pack_model,
                      load_or_compute_sensitivity, assign_mixed_bits, FIRST_LAYER, LAST_LAYER,
                      fp32_model_bytes, fp32_weight_bytes, average_weight_bits, measured_size,
                      activation_memory, print_size_report)


def get_args():
    parser = argparse.ArgumentParser(description='Compress MobileNetV2')
    parser.add_argument('--ckpt', type=str, default='./checkpoints_v2/final.pth')
    parser.add_argument('--width_mult', type=float, default=1.0)
    # compression settings
    parser.add_argument('--w_bits', '--weight_quant_bits', dest='w_bits', type=int, default=8,
                        help='weight bits (2..8)')
    parser.add_argument('--a_bits', '--activation_quant_bits', dest='a_bits', type=int, default=8,
                        help='activation bits')
    parser.add_argument('--dw_bits', type=int, default=0, help='bits for depthwise convs (0 = same as w_bits)')
    parser.add_argument('--w_clip', type=str, default='mse', choices=['mse', 'max'],
                        help='weight scale init: MSE clipping search, or plain max|w|')
    parser.add_argument('--per_channel', type=int, default=1, help='1 = per-channel scales, 0 = per-tensor')
    parser.add_argument('--scale_bits', type=int, default=16, choices=[16, 32], help='store scales in FP16 or FP32')
    parser.add_argument('--a_calib', type=str, default='percentile', choices=['minmax', 'percentile'])
    parser.add_argument('--keep_first_last_8bit', type=int, default=1)
    parser.add_argument('--calib_images', type=int, default=2000)
    # mixed precision from layer sensitivity
    parser.add_argument('--mixed_precision', type=int, default=0, help='1 = per-layer bits from sensitivity')
    parser.add_argument('--mp_target', type=float, default=3.0, help='target average weight bits')
    parser.add_argument('--mp_low', type=int, default=2, help='bits for the least sensitive layers')
    parser.add_argument('--mp_high', type=int, default=4, help='bits for the most sensitive layers')
    parser.add_argument('--sens_file', type=str, default='', help='cache file for sensitivity (default: next to ckpt)')
    # QAT + distillation settings
    parser.add_argument('--qat_epochs', type=int, default=0, help='0 = only post-training quantization')
    parser.add_argument('--qat_lr', type=float, default=0.005)
    parser.add_argument('--grad_clip', type=float, default=5.0, help='gradient norm clipping during QAT (0 = off)')
    parser.add_argument('--kd_alpha', type=float, default=0.7, help='weight of the distillation loss')
    parser.add_argument('--kd_temp', type=float, default=4.0, help='softmax temperature for distillation')
    # general
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--data_dir', type=str, default='./data')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--limit_batches', type=int, default=0, help='limit QAT batches per epoch (quick tests)')
    parser.add_argument('--no_wandb', action='store_true')
    return parser.parse_args()


def distillation_loss(student_out, teacher_out, targets, alpha, T):
    soft_student = F.log_softmax(student_out / T, dim=1)
    soft_teacher = F.softmax(teacher_out / T, dim=1)
    kd = F.kl_div(soft_student, soft_teacher, reduction='batchmean') * T * T
    ce = F.cross_entropy(student_out, targets)
    return alpha * kd + (1 - alpha) * ce

#QAT with Distillation
def qat_finetune(qmodel, teacher, train_loader, test_loader, args, device, log):
    teacher.eval()
    optimizer = torch.optim.SGD(qmodel.parameters(), lr=args.qat_lr, momentum=0.9, weight_decay=0)

    for epoch in range(args.qat_epochs):
        lr = args.qat_lr * 0.5 * (1 + math.cos(math.pi * epoch / args.qat_epochs))   # cosine decay
        for g in optimizer.param_groups:
            g['lr'] = lr

        qmodel.train()
        for i, (x, y) in enumerate(train_loader):
            if args.limit_batches and i >= args.limit_batches:
                break
            x, y = x.to(device), y.to(device)
            with torch.no_grad():
                t_out = teacher(x)
            loss = distillation_loss(qmodel(x), t_out, y, args.kd_alpha, args.kd_temp)
            optimizer.zero_grad()
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(qmodel.parameters(), args.grad_clip)
            optimizer.step()

        acc = evaluate(qmodel, test_loader, device)
        print(f'QAT epoch {epoch + 1}/{args.qat_epochs} | lr {lr:.5f} | last loss {loss.item():.4f} | test acc {acc:.2f}%')
        log({'qat_epoch': epoch + 1, 'qat_test_acc': acc})

        if not all(torch.isfinite(p).all() for p in qmodel.parameters()) or acc <= 15.0:
            raise RuntimeError(f'QAT diverged at epoch {epoch + 1} (test acc {acc:.2f}%). '
                               f'Try a lower --qat_lr or --grad_clip.')


def main():
    args = get_args()
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    use_wandb = not args.no_wandb
    if use_wandb:
        import wandb
        bits_name = f'mp{args.mp_target:g}' if args.mixed_precision else f'w{args.w_bits}'
        run_name = f'{bits_name}_a{args.a_bits}_{args.w_clip}_qat{args.qat_epochs}'
        wandb.init(project='mobilenetv2-cifar10', job_type='compress', config=vars(args), name=run_name)

    def log(d):
        if use_wandb:
            wandb.log(d)

    train_loader, test_loader = get_cifar10(args.batch_size, args.num_workers, args.data_dir)
    calib_loader = get_calibration_loader(args.calib_images, args.batch_size, args.num_workers,
                                          args.data_dir, args.seed)

    # FP32 model
    model = MobileNetV2(num_classes=10, width_mult=args.width_mult)
    model.load_state_dict(torch.load(args.ckpt, map_location='cpu'))
    model.to(device).eval()

    fp32_acc = evaluate(model, test_loader, device)
    fp32_model_b = fp32_model_bytes(model)
    fp32_weight_b = fp32_weight_bytes(model)
    print(f'FP32 test accuracy: {fp32_acc:.2f}%')

    teacher = copy.deepcopy(model) if args.qat_epochs > 0 else None

    # BN folding
    fold_bn(model)
    folded_acc = evaluate(model, test_loader, device)
    print(f'After BN folding:   {folded_acc:.2f}%')

    # mixed precision
    layer_bits = {}
    if args.mixed_precision:
        sens_file = args.sens_file or args.ckpt.replace('.pth', '_sensitivity.json')
        sens = load_or_compute_sensitivity(sens_file, model, calib_loader, device, probe_bits=args.mp_low,
                                           per_channel=bool(args.per_channel), clip=args.w_clip)
        exclude = (FIRST_LAYER, LAST_LAYER) if args.keep_first_last_8bit else ()
        layer_bits = assign_mixed_bits(sens, args.mp_target, args.mp_low, args.mp_high, exclude)
        n_low = sum(1 for b in layer_bits.values() if b == args.mp_low)
        print(f'Mixed precision: {n_low} layers at {args.mp_low} bits, '
              f'{len(layer_bits) - n_low} layers at {args.mp_high} bits (sensitivity file: {sens_file})')

    # insert quantizers + calibrate
    dw_bits = args.dw_bits if args.dw_bits > 0 else args.w_bits
    swap_to_quant_modules(model, w_bits=args.w_bits, a_bits=args.a_bits, dw_bits=dw_bits,
                          per_channel=bool(args.per_channel), scale_bits=args.scale_bits,
                          a_calib=args.a_calib, keep_first_last_8bit=bool(args.keep_first_last_8bit),
                          w_clip=args.w_clip, layer_bits=layer_bits)
    model.to(device)
    calibrate(model, calib_loader, device)
    ptq_acc = evaluate(model, test_loader, device)
    print(f'After PTQ: {ptq_acc:.2f}%')

    # QAT with distillation
    final_acc = ptq_acc
    if args.qat_epochs > 0:
        qat_finetune(model, teacher, train_loader, test_loader, args, device, log)
        final_acc = evaluate(model, test_loader, device)   # activation ranges stay frozen (as in QAT)
        print(f'After QAT: {final_acc:.2f}%')

    avg_bits = average_weight_bits(model)
    pack_model(model)
    packed_acc = evaluate(model, test_loader, device)
    print(f'Packed model accuracy: {packed_acc:.2f}%  (fake-quant: {final_acc:.2f}%)')
    if abs(packed_acc - final_acc) > 0.1:
        print('WARNING: packed and fake-quant accuracy differ, check the packing code')

    size = measured_size(model)
    act = activation_memory(model, device)
    print_size_report(fp32_model_b, fp32_weight_b, size, act, avg_bits)

    weight_b = size['weight_codes'] + size['weight_scales']
    results = {
        'fp32_acc': fp32_acc,
        'ptq_acc': ptq_acc,
        'top1_acc': packed_acc,
        'acc_drop': fp32_acc - packed_acc,
        'avg_weight_bits': avg_bits,
        'fp32_model_mb': fp32_model_b / 1024 / 1024,
        'model_size_mb': size['total'] / 1024 / 1024,
        'overhead_kb': size['overhead'] / 1024,
        'weight_scales_kb': size['weight_scales'] / 1024,
        'biases_kb': size['biases'] / 1024,
        'act_qparams_bytes': size['act_qparams'],
        'model_compression_ratio': fp32_model_b / size['total'],
        'weight_compression_ratio': fp32_weight_b / weight_b,
        'activation_compression_ratio': act['fp32_total'] / act['quant_total'],
        'activation_kb_fp32': act['fp32_total'] / 1024,
        'activation_kb_quant': act['quant_total'] / 1024,
    }
    if use_wandb:
        for k, v in results.items():
            wandb.summary[k] = v
        wandb.finish()


if __name__ == '__main__':
    main()