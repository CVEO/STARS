# STARS

## Project Description
STARS is a deep learning-based framework for remote sensing image semantic segmentation, designed for pixel-level classification of high-resolution remote sensing imagery.

## Supported Datasets
- **Potsdam**: 6 categories (Impervious surfaces, Building, Low vegetation, Tree, Car, Clutter)
- **Vaihingen**: 6 categories
- **WHUOptSAR**: 7 categories

## Project Structure

```
├── train.py                    # Main training script
├── local_constant.py           # Configuration constants (dataset paths, class numbers, etc.)
├── readme.md                   # Project documentation (this file)
└── src/
    ├── starsv2.py            # STARS v2 model implementation
    ├── stars.py              # STARS model implementation
    ├── metric.py             # Evaluation metrics (IoU, mF1, Accuracy, etc.)
    ├── potsdam.py            # Potsdam dataset loader
    ├── whuoptsar.py          # WHUOptSAR dataset loader
    ├── transform.py          # Data augmentation/preprocessing
    └── __init__.py           # Package initialization
```

## Core Functional Modules

### Model Architecture
- FPN structure based on a ResNet50 backbone.
- Supports feature fusion and segmentation block upsampling.
- Outputs multi-class semantic segmentation logit maps.

### Evaluation Metrics
- Confusion matrix calculation.
- Overall Accuracy (OA).
- Mean F1 Score (mF1).
- Intersection over Union (IoU).

### Training Tools
- Utilizes PyTorch + Accelerate library to support distributed training.
- AdamW optimizer + StepLR learning rate scheduler.
- Support for gradient accumulation.

## Quick Start

1. **Configure Dataset Paths**
   - Edit `local_constant.py` to set the dataset root directory.

2. **Train the Model**
   ```bash
   python train.py --dataset potsdam --batch_size 8 --lr 0.001 --img_size 512
   ```

3. **Supported Arguments**
   - `--dataset`: Select dataset (potsdam / vaihingen / whuoptsar).
   - `--batch_size`: Batch size.
   - `--lr`: Learning rate.
   - `--img_size`: Input image size.
   - `--model`: Model selection.
   - `--sam_arch`: SAM architecture selection.
   - `--save_dir`: Directory to save models.

## Dependencies
- PyTorch
- Torchvision
- Accelerate
- OpenCV
- NumPy