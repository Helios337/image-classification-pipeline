# Image Classification Pipeline

End-to-end image classification pipeline supporting CIFAR-100, Food-101, and custom datasets. Features ResNet18 and custom CNN architectures with training, evaluation, and FastAPI inference.

## Quick Start

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## Training

### CIFAR-100 (default)
```bash
python train.py --dataset cifar100 --epochs 50 --batch-size 64
```

### Food-101
```bash
python train.py --dataset food101 --epochs 30 --batch-size 32 --image-size 224
```

### Custom dataset
Place images in `./data/train/class_name/` structure:
```bash
python train.py --dataset custom --data-dir ./data --epochs 50
```

## Inference Server

```bash
# Set checkpoint path and start
MODEL_PATH=./checkpoints/best_model.pth python server.py
# → http://localhost:8000

# Test it
curl -X POST -F "file=@image.jpg" http://localhost:8000/predict
```

## Test Pipeline

```bash
python test_pipeline.py
```

## Project Structure

```
├── src/
│   ├── __init__.py      # Package exports
│   ├── dataset.py       # Datasets, transforms, loaders
│   └── models.py        # Architectures, trainer, early stopping
├── train.py             # Training entry point
├── server.py            # FastAPI inference server
├── test_pipeline.py     # Unit tests (transforms, models, trainer)
├── hermes_agent.py      # Post-training evaluation script
└── requirements.txt
```

## Features

- **Datasets**: CIFAR-100, Food-101, custom folder structure
- **Models**: ResNet18, custom CNN classifier (with/without pretrained)
- **Training**: AdamW, cosine LR schedule, label smoothing, early stopping, MLflow
- **Augmentations**: Horizontal flip, rotation, shift/scale, noise, blur, color jitter, coarse dropout
- **Inference**: FastAPI with lazy model loading, top-5 predictions, confidence scores
- **Export**: ONNX export support