# CNN-Based Image Classifier for Malaysian Product Recognition

WID3011 Deep Learning — Mid-Term Break Assignment, Semester 2 Session 2025/2026  
**Lim Zi Yang** · 23005022 · Universiti Malaya

## Overview

A 10-class image classifier for Malaysian foods and products, comparing a custom CNN trained from scratch against a fine-tuned ResNet-50. Dataset was self-curated from Google Images.

| Model | Val Acc | Test Acc | Train Time |
|---|---|---|---|
| Custom CNN | 67.26% | 57.69% | 2744.4s |
| ResNet-50 (Transfer Learning) | **96.46%** | **89.23%** | 1700.3s |


## Classes

`boh_tea` · `cendol` · `char_kuey_teow` · `kaya_toast` · `kuih_lapis` · `maggi_mee` · `milo` · `nasi_lemak` · `roti_canai` · `satay`


## Dataset

- **Source:** Google Images, manually screened
- **Total:** 1,191 images across 10 classes
- **Split:** 80/10/10 (train/val/test), fixed seed 42
- **Class imbalance:** boh_tea (73) to milo (166)

Imbalance handled via:
- `WeightedRandomSampler` during training
- Inverse-frequency weighted `CrossEntropyLoss`

## Project Structure

```
.
├── data/
│   ├── raw/            
│   ├── train/
│   ├── val/
│   └── test/
├── outputs/           
├── main.ipynb
├── custom_cnn_best.pth
└── resnet50_best.pth
```

## Setup

```bash
pip install torch torchvision numpy matplotlib seaborn scikit-learn tqdm pillow
```


## Usage

Open `main.ipynb` and run cells in order:

- **Part A** — Dataset split and augmentation setup
- **Part B** — Custom CNN training (50 epochs)
- **Part C** — ResNet-50 two-phase fine-tuning (10 + 20 epochs)
- **Part D** — Evaluation, confusion matrix, misclassified sample analysis

## Custom CNN Architecture

Four conv blocks (3→32→64→128→256 channels), each with BN + ReLU + MaxPool, followed by adaptive average pooling and a FC head (256→512→10) with 50% dropout.

- **Total parameters:** 526,090
- **Final receptive field:** 46×46px (≈20% of 224×224 input)

---

## ResNet-50 Fine-Tuning

**Phase 1** (10 epochs, lr=1e-3): Freeze backbone, train FC head only (20,490 params) → 91.15% val acc  
**Phase 2** (20 epochs, lr=1e-4): Unfreeze layer4 (+14.9M params) → 96.46% val acc

---

## Training Config

| Setting | Value |
|---|---|
| Optimizer | Adam |
| Weight decay | 1e-4 |
| LR scheduler | ReduceLROnPlateau (patience=5, factor=0.5) |
| Batch size | 32 |
| Loss | Weighted CrossEntropyLoss |
