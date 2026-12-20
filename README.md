# ZWP-DETR Minimal Reproducibility Package

This repository provides the minimal, self-contained model source code, configuration files, trained EMA weights (PyTorch `.pth` and verified ONNX `.onnx`), and standalone inference/evaluation/training scripts for **ZWP-DETR** (M3: RT-DETRv4-S with Wavelet Detail Attention and PixelShuffle) and its **Baseline** (M0: RT-DETRv4-S).

## 1. Directory Structure

```text
.
├── README.md
├── requirements.txt
├── configs/
│   ├── zwp_detr_m3.yml
│   └── baseline_m0.yml
├── engine/
├── zwp_detr/
│   ├── geometry.py
│   ├── postprocessor.py
│   ├── solver.py
│   ├── transforms.py
│   └── models/
│       ├── ablation_modules.py
│       └── hybrid_encoder.py
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   ├── infer_pytorch.py
│   └── infer_onnx.py
└── weights/
    ├── ZWP_DETR_M3_best.pth
    ├── ZWP_DETR_M0_best.pth
    ├── ZWP_DETR_M3_960.onnx
    └── ZWP_DETR_M0_960.onnx
```

## 2. Environment Setup

Tested with Python 3.11.9, PyTorch 2.5.0+cu118 (and PyTorch 2.4.1), ONNX 1.17.0, and ONNX Runtime 1.21.0.

```bash
conda create -n zwp-detr python=3.11.9 -y
conda activate zwp-detr
pip install -r requirements.txt
```

For ONNX-only inference (`scripts/infer_onnx.py`), only `numpy`, `Pillow`, and `onnxruntime` are required.

## 3. Training Settings and Checkpoint Selection

All archived models follow the exact same protocol recorded in `configs/zwp_detr_m3.yml` and `configs/baseline_m0.yml`:

| Setting | Value |
| :--- | :--- |
| Backbone | HGNetv2-B0 (`return_idx: [1, 2, 3]`, `use_lab: true`) |
| Neck / Encoder | HybridEncoder (`hidden_dim: 256`, `in_channels: [256, 512, 1024]`) |
| M3 Modules | 3 Wavelet Detail Attention (WDA, `wavelet_reduction: 16`) + 2 PixelShuffle upsamplers |
| M0 Modules | Standard HybridEncoder (`use_wavelet_attention: false`, `use_pixelshuffle: false`) |
| Decoder | DFINETransformer (3 layers, 300 queries, 100 denoising queries, `reg_max: 32`) |
| Input Geometry | Isotropic `960 × 960` centered Letterbox, RGB `[0, 1]`, constant black padding (`fill = 0`) |
| Training Budget | 200 epochs, three random seeds (`42, 43, 44`; released weights from `seed = 42`), AMP enabled (`GradScaler`) |
| Batch Size | Train `4`, Validation `8` |
| Optimizer | AdamW (backbone LR `1e-4`, encoder/decoder LR `2e-4`, weight decay `1e-4`, zero weight decay on norm/bn/bias) |
| LR Schedule | FlatCosine (`warmup_iter: 200`, `flat_epoch: 29`, `no_aug_epoch: 8`, `lr_gamma: 0.5`) |
| EMA | `ModelEMA` (`decay: 0.9999`, `warmups: 1000`, `start: 0`) |
| Augmentations | Mosaic (`p = 0.5`, output `480`, `fill = 0`), MixUp (`p = 0.5`), RandomPhotometricDistort (`p = 0.5`), RandomZoomOut (`fill = 0`), RandomIoUCrop (`p = 0.8`), RandomHorizontalFlip; disabled after epoch 50 (`stop_epoch = 50`) |
| Checkpoint Selection | Strictly selected on the validation split by highest validation COCO AP using the EMA weights; test metrics are never inspected during training or checkpoint selection |
| Postprocessing | Inverse-letterbox mapping back to original image XYXY pixel coordinates (`LetterboxPostProcessor`) |

## 4. Trained Weights

The checkpoints below are the validation-best EMA weights from the canonical `seed = 42` run (pass `--seed 42 / 43 / 44` to `scripts/train.py` to reproduce all three seeds):

| File | Model | Selected Epoch (0-based) | Format |
| :--- | :--- | :---: | :--- |
| `weights/ZWP_DETR_M3_best.pth` | ZWP-DETR (M3) | 53 | PyTorch EMA |
| `weights/ZWP_DETR_M0_best.pth` | Baseline (M0) | 56 | PyTorch EMA |
| `weights/ZWP_DETR_M3_960.onnx` | ZWP-DETR (M3) | 53 | ONNX opset 16, FP32, `[1,3,960,960]` |
| `weights/ZWP_DETR_M0_960.onnx` | Baseline (M0) | 56 | ONNX opset 16, FP32, `[1,3,960,960]` |

## 5. Quick Start

### 5.1 Standalone ONNX Inference

```bash
python scripts/infer_onnx.py \
  --model weights/ZWP_DETR_M3_960.onnx \
  --image /path/to/image.jpg \
  --threshold 0.5
```

### 5.2 PyTorch EMA Inference

```bash
python scripts/infer_pytorch.py \
  --config configs/zwp_detr_m3.yml \
  --checkpoint weights/ZWP_DETR_M3_best.pth \
  --image /path/to/image.jpg \
  --threshold 0.5 \
  --device cpu
```

Replace `--config configs/baseline_m0.yml --checkpoint weights/ZWP_DETR_M0_best.pth` to run M0.

### 5.3 COCO Evaluation

```bash
python scripts/evaluate.py \
  --config configs/zwp_detr_m3.yml \
  --checkpoint weights/ZWP_DETR_M3_best.pth \
  --img-folder /path/to/val/images \
  --ann-file /path/to/instances_val.json \
  --device cpu \
  --batch 1
```

### 5.4 Training

```bash
python scripts/train.py \
  --config configs/zwp_detr_m3.yml \
  --train-img /path/to/train/images \
  --train-ann /path/to/instances_train.json \
  --val-img /path/to/val/images \
  --val-ann /path/to/instances_val.json \
  --output-dir ./output/zwp_detr_m3 \
  --epochs 200 \
  --seed 42 \
  --device cuda:0
```

## 6. Data Availability

The commercial orchard dataset is subject to grower collaboration agreements and is not bundled in this repository; it is available from the corresponding author upon reasonable request. Datasets organized in standard COCO format (images directory plus `instances_train.json` / `instances_val.json`) can be used directly with `scripts/train.py` and `scripts/evaluate.py`.

## 7. Scope Note

The exported ONNX models cover the RGB fruit-cluster detector (`images [1,3,960,960]` to `labels [1,300]`, `boxes [1,300,4]` in canvas XYXY coordinates, `scores [1,300]`). Inverse-letterbox restoration is implemented in `scripts/infer_onnx.py` and `zwp_detr/postprocessor.py`. Downstream Cr-Otsu segmentation, depth aggregation, and camera I/O remain external to the ONNX graph.
