# MobileNet-v2 on CIFAR-10: Training and Compression

CS6886W — Systems Engineering for Deep Learning, Assignment 2

This repository trains MobileNet-v2 on CIFAR-10 from scratch and compresses it using quantization implemented from scratch (no PyTorch quantization APIs). The compression combines per-channel weight quantization with MSE clipping, asymmetric activation quantization, sensitivity-based mixed precision, quantization-aware training (QAT) with knowledge distillation, and real sub-byte bit-packing.

W&B project: https://wandb.ai/varull-indian-institute-of-technology-madras/mobilenetv2-cifar10

## Results

| Model | Top-1 acc. | Size (in memory) | Model CR | Weight CR | Activation CR |
|---|---|---|---|---|---|
| FP32 baseline | 95.81 % | 8.663 MB | 1.00× | 1.00× | 1.00× |
| **MP-2.5/A8 (final)** | **95.60 %** | **0.718 MB** | **12.06×** | **12.26×** | 4.00× |
| MP-2.5/A6 (alternative) | 95.50 % | 0.718 MB | 12.06× | 12.26× | 5.33× |
| Uniform W2/A8 + QAT (max compression) | 91.51 % | 0.600 MB | 14.43× | 14.81× | 4.00× |

MP-2.5 = mixed 2/4-bit weights with an average of 2.49 bits per weight. A8/A6 = 8-bit/6-bit activations. Sizes are in MB. FP32 is 9.084 MB in decimal units. All sizes include FP16 scales, FP16 biases, activation quantization parameters and metadata.

## Repository structure

| File | Purpose |
|---|---|
| `dataloader.py` | CIFAR-10 transforms, train/test loaders, seeded calibration subset |
| `model.py` | MobileNet-v2 adapted for 32×32 inputs (stride-1 stem and stage 2) |
| `train.py` | Baseline training: SGD + Nesterov, 5-epoch warm-up + cosine, label smoothing, resume, W&B logging |
| `evaluate_report.py` | Per-class accuracy, confusion matrix, top confusions, loss/accuracy curves |
| `quantize.py` | BN folding, weight/activation quantizers, sensitivity analysis, mixed precision, bit-packing, size and activation accounting |
| `test.py` | Compression driver: PTQ → optional QAT + KD → pack → evaluate → log to W&B |
| `utils.py` | Seeding and evaluation helpers |
| `check_packing.py` | Sanity checks for packing, packed vs. fake-quant equivalence and size accounting |
| `sweep.yaml` | W&B sweep: 30 PTQ runs |
| `sweep_qat.yaml` | W&B sweep: 6 mixed-precision + QAT runs |
| `sweep_qat_uniform.yaml` | W&B sweep: 3 uniform + QAT runs |

## Environment

Results were produced on Google Colab with:

| Component | Version |
|---|---|
| GPU | NVIDIA Tesla T4 |
| CUDA | 13.0 |
| Python | 3.13.16 |
| PyTorch | 2.14.1+cu130 |
| torchvision | 0.29.1+cu130 |
| NumPy | 2.4.6 |
| Matplotlib | 3.10.0 |
| Pillow | 11.3.0 |
| wandb | 0.28.1 |

## Setup

```bash
git clone https://github.com/varull/A2-mobilenetv2-compression.git
cd A2-mobilenetv2-compression
pip install -r requirements.txt
wandb login            # optional; add --no_wandb to train.py or test.py to skip logging
```

CIFAR-10 is downloaded automatically to `./data` on first run.

**Note:** model checkpoints (`*.pth`) are not stored in the repository. Step 1 below must be run first to create `./checkpoints_v2/final.pth`, which steps 3 and 4 need.

## Reproducing the results

### 1. Train the FP32 baseline (95.81 %)

```bash
python train.py --epochs 250 --seed 42 --num_workers 2 --save_dir ./checkpoints_v2
```

This saves `final.pth`, `last.pth` and `history.json` to `./checkpoints_v2`. At the end it also writes `curves.png`, `confusion_matrix.png` and `metrics.json`.

If the session disconnects, add `--resume` to the same command. The model, optimizer and LR scheduler are restored from `last.pth`, and the W&B run ID from `wandb_run_id.txt` in the same directory.

To regenerate the evaluation report from a saved checkpoint:

```bash
python evaluate_report.py --ckpt ./checkpoints_v2/final.pth \
    --history ./checkpoints_v2/history.json --out_dir ./checkpoints_v2
```

### 2. Sanity-check the compression code

```bash
python check_packing.py
```

### 3. Compress the model

`test.py` loads `./checkpoints_v2/final.pth` by default.

```bash
# Final model: MP-2.5/A8 (0.718 MB, 12.06x, 95.60 %)
python test.py --mixed_precision 1 --mp_target 2.5 --a_bits 8 --qat_epochs 8 --qat_lr 0.005 --w_clip mse

# Alternative: MP-2.5/A6 (5.33x activation compression, 95.50 %)
python test.py --mixed_precision 1 --mp_target 2.5 --a_bits 6 --qat_epochs 8 --qat_lr 0.005 --w_clip mse

# Uniform post-training quantization
python test.py --weight_quant_bits 8 --activation_quant_bits 8
```

### 4. Run all 39 experiments (W&B sweeps)

```bash
wandb sweep sweep.yaml               # 30 PTQ runs
wandb sweep sweep_qat.yaml           # 6 mixed-precision + QAT runs
wandb sweep sweep_qat_uniform.yaml   # 3 uniform + QAT runs

# Run each sweep with the ID printed by the command above
wandb agent varull-indian-institute-of-technology-madras/mobilenetv2-cifar10/<sweep_id>
```

## Main options of `test.py`

| Flag | Default | Meaning |
|---|---|---|
| `--w_bits` / `--weight_quant_bits` | 8 | Weight bits (2–8) |
| `--a_bits` / `--activation_quant_bits` | 8 | Activation bits |
| `--w_clip` | `mse` | Weight scale rule: `mse` clipping search or `max` |
| `--per_channel` | 1 | Per-output-channel (1) or per-tensor (0) weight scales |
| `--scale_bits` | 16 | Store scales in FP16 or FP32 |
| `--a_calib` | `percentile` | Activation range calibration: `percentile` or `minmax` |
| `--keep_first_last_8bit` | 1 | Keep stem conv and classifier at 8 bits |
| `--dw_bits` | 0 | Separate bits for depthwise convs (0 = same as `w_bits`) |
| `--mixed_precision` | 0 | Per-layer 2/4-bit allocation from layer sensitivity |
| `--mp_target` | 3.0 | Target average weight bits for mixed precision |
| `--qat_epochs` | 0 | QAT epochs (0 = post-training quantization only) |
| `--qat_lr` | 0.005 | QAT learning rate |
| `--kd_alpha`, `--kd_temp` | 0.7, 4.0 | Distillation weight and temperature |
| `--grad_clip` | 5.0 | Gradient-norm clipping during QAT |
| `--no_wandb` | off | Disable W&B logging |

## Seeds and determinism

- `--seed 42` (default) seeds Python `random`, NumPy and PyTorch (CPU and CUDA).
- cuDNN runs with `deterministic=True` and `benchmark=False`.
- The 2,000-image calibration subset is drawn with a seeded generator (seed 42).
- Layer sensitivity is computed once and cached in `checkpoints_v2/final_sensitivity.json`, so every mixed-precision run uses the same bit allocation.
- The baseline run was resumed once (at epoch 107) after a disconnect, and the random-number state is not restored on resume, so it is not bit-for-bit reproducible.