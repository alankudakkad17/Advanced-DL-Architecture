# DenseNet for Land Use Classification

A DenseNet built from scratch in PyTorch and trained on the UC Merced Land Use dataset. Its results are compared with a pre-trained DenseNet-121 used as a feature extractor (transfer learning).

## Overview

- **Task:** classify aerial images into 21 land use classes.
- **Dataset:** [UC Merced Land Use](https://www.kaggle.com/datasets/zeadomar/uc-mercedland), with 100 images per class (2,100 images in total).
- **Approach 1: DenseNet from scratch.** I implemented `DenseLayer`, `DenseBlock`, `TransitionLayer` and the full `DenseNet` model, then trained it for 20 epochs.
- **Approach 2: feature extraction.** I loaded `densenet121` with ImageNet weights, froze the backbone and trained only a new 21-class classifier, for 5 epochs.

## Project structure

```
.
├── C3_M1_Lab_3_densenet.ipynb   # Main notebook: model, training, evaluation
└── helper_utils.py              # Data loading, training loop, plotting utilities
```

The dataset and the pre-trained weights are not part of this repository. See **Setup** below for how to get them.

## Model architecture

| Component | What it does |
|---|---|
| `DenseLayer` | BN → ReLU → 1x1 conv (bottleneck, `bn_size * growth_rate` channels) → BN → ReLU → 3x3 conv (`growth_rate` new channels). Its output is concatenated with its input. |
| `DenseBlock` | A stack of `DenseLayer`s. Layer *i* receives `in_channels + i * growth_rate` channels. |
| `TransitionLayer` | BN → ReLU → 1x1 conv (halves the channels, `compression_factor=0.5`) → 2x2 average pooling (halves height and width). |
| `DenseNet` | Stem (7x7 conv, stride 2, followed by max pooling) → dense blocks `(6, 12, 24, 16)` with transitions between them → global average pooling → linear classifier. |

Default settings: `growth_rate=32`, `num_init_features=64`, `bn_size=4`, `compression_factor=0.5`.

## Data pipeline

- **Split:** stratified 80/20 train/validation, with the same split in every class (seed 42).
- **Training transforms:** resize to 256, random crop to 224, horizontal and vertical flips, ±15° rotation, normalization.
- **Validation transforms:** resize to 224×224, normalization.
- **Normalization:** mean `[0.485, 0.490, 0.451]`, std `[0.214, 0.197, 0.191]`, pre-calculated for this dataset.
- **Batch size:** 32.

## Training

- **Loss and optimizer:** `CrossEntropyLoss` with Adam (lr = 0.001).
- **Precision:** mixed-precision (float16) training via `torch.amp`. The gradient scaler is used on CUDA and CPU and turned off on MPS.
- **Device:** chosen automatically, in the order CUDA → MPS → CPU.
- **Metrics:** validation accuracy is macro-averaged, using `torchmetrics`. A confusion matrix is recorded for every epoch.
- **Checkpoints:** the weights from the epoch with the best validation accuracy are saved to `saved_models/` and reloaded when training ends.

## `helper_utils.py` functions

| Function | Purpose |
|---|---|
| `create_datasets` | Loads the dataset with `ImageFolder`, does the stratified split and applies the train/validation transforms. |
| `create_dataloaders` | Builds the train DataLoader (shuffled) and the validation DataLoader (not shuffled). |
| `show_sample_images` | Shows one random training image per class. |
| `display_torch_summary` | Shows a `torchinfo` summary as an HTML table. |
| `training_loop_16_mixed` | Runs the mixed-precision train and validation loop. Returns the best model, the training history and the best confusion matrix. |
| `plot_training_history` | Plots the loss and accuracy curves and marks the best epoch. |
| `visualize_predictions` | Shows predictions for one validation image per class, with correct ones in green and wrong ones in red. |
| `plot_confusion_matrix` | Prints per-class accuracy and plots the confusion matrix. |
| `load_pretrained_densenet` | Loads DenseNet-121 from local weights, can freeze the backbone, and replaces the classifier. |
| `unnormalize` | Reverses the normalization so images can be displayed. |

## Setup

```bash
pip install torch torchvision torchinfo torchmetrics scikit-learn matplotlib numpy pandas tqdm jupyter
```

1. Download the [UC Merced Land Use dataset](https://www.kaggle.com/datasets/zeadomar/uc-mercedland) and place it at `./UCMerced_LandUse/Images/`, with one folder per class.
2. Download the DenseNet-121 ImageNet weights from `https://download.pytorch.org/models/densenet121-a639ec97.pth` and save the file as `./pretrained_densenet_weights/densenet121-a639ec97.pth`.
3. Open `C3_M1_Lab_3_densenet.ipynb` and run all cells. The `saved_models/` folder is created automatically during training.

The folder layout after setup:

```
.
├── C3_M1_Lab_3_densenet.ipynb
├── helper_utils.py
├── UCMerced_LandUse/Images/<class folders>
├── pretrained_densenet_weights/densenet121-a639ec97.pth
└── saved_models/                # created during training
```

## Results

| Model | Trained parameters | Epochs | Validation accuracy |
|---|---|---|---|
| Custom DenseNet (from scratch) | All | 20 | ~78% |
| DenseNet-121 (feature extraction) | Classifier only | 5 | Higher than from scratch |

- **From scratch:** the model learns well despite the small dataset. Most of its mistakes are between visually similar classes, such as dense, medium and sparse residential.
- **Pre-trained:** this model beats the from-scratch one in a quarter of the epochs, because its ImageNet features already transfer well to aerial images.

*Your numbers may differ slightly depending on hardware and random seed. Fill in your exact values from the notebook output.*

## Notes

- `unnormalize()` in `helper_utils.py` hard-codes this dataset's mean and std. If you change the normalization, update it there as well.
- `visualize_predictions` uses a fixed 3×7 grid, sized for 21 classes.
