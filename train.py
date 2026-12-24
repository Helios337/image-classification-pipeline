#!/usr/bin/env python3
"""
Training script for image classification pipeline.
Supports CIFAR-100, Food-101, and custom datasets.
"""

import argparse
import sys
from pathlib import Path

import torch

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.dataset import load_cifar100, load_food101, create_dataloaders
from src.models import CustomResNet, CNNClassifier, Trainer, pick_device


def parse_args():
    parser = argparse.ArgumentParser(description='Train image classification model')
    
    # Dataset
    parser.add_argument('--dataset', type=str, default='cifar100',
                        choices=['cifar100', 'food101', 'custom'],
                        help='Dataset to use for training')
    parser.add_argument('--data-dir', type=str, default='./data',
                        help='Directory containing dataset')
    parser.add_argument('--image-size', type=int, default=224,
                        help='Image size for training')
    
    # Model
    parser.add_argument('--model', type=str, default='resnet18',
                        choices=['resnet18', 'cnn_classifier'],
                        help='Model architecture')
    parser.add_argument('--pretrained', action='store_true',
                        help='Use pretrained backbone')
    parser.add_argument('--dropout', type=float, default=0.5,
                        help='Dropout rate')
    
    # Training
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of epochs')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=1e-4,
                        help='Weight decay')
    parser.add_argument('--label-smoothing', type=float, default=0.1,
                        help='Label smoothing')
    
    # Optimization
    parser.add_argument('--lr-scheduler-factor', type=float, default=0.5,
                        help='LR scheduler factor')
    parser.add_argument('--lr-scheduler-patience', type=int, default=5,
                        help='LR scheduler patience')
    parser.add_argument('--early-stopping-patience', type=int, default=10,
                        help='Early stopping patience')
    
    # Output
    parser.add_argument('--checkpoint-dir', type=str, default='./checkpoints',
                        help='Directory for model checkpoints')
    parser.add_argument('--log-dir', type=str, default='./logs',
                        help='Directory for training logs')
    parser.add_argument('--experiment-name', type=str, default='image_classification',
                        help='Experiment name for MLflow')
    parser.add_argument('--mlflow', action='store_true',
                        help='Enable MLflow logging')
    parser.add_argument('--num-workers', type=int, default=4,
                        help='Number of data loader workers')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--device', type=str, default='auto',
                        help='auto, cuda, mps or cpu')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Set seed
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    
    # Device
    device = pick_device(args.device)
    print(f"Using device: {device}")
    
    # Load dataset
    print(f"\nLoading {args.dataset} dataset...")
    
    if args.dataset == 'cifar100':
        train_loader, val_loader, classes = load_cifar100(
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            image_size=args.image_size,
            num_workers=args.num_workers
        )
    elif args.dataset == 'food101':
        train_loader, val_loader, classes = load_food101(
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            image_size=args.image_size,
            num_workers=args.num_workers
        )
    else:
        # Custom dataset
        train_loader, val_loader, classes = create_dataloaders(
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            image_size=args.image_size,
            train_split=0.8,
            num_workers=args.num_workers,
            seed=args.seed
        )
    
    print(f"Number of classes: {len(classes)}")
    print(f"Classes: {classes[:10]}{'...' if len(classes) > 10 else ''}")
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    
    # Create model
    print(f"\nCreating {args.model} model...")
    
    if args.model == 'resnet18':
        model = CustomResNet(
            num_classes=len(classes),
            dropout_rate=args.dropout,
            init_weights=True
        )
    elif args.model == 'cnn_classifier':
        model = CNNClassifier(
            num_classes=len(classes),
            dropout_rate=args.dropout,
            pretrained=args.pretrained
        )
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Training config
    config = {
        'learning_rate': args.lr,
        'weight_decay': args.weight_decay,
        'label_smoothing': args.label_smoothing,
        'lr_scheduler_factor': args.lr_scheduler_factor,
        'lr_scheduler_patience': args.lr_scheduler_patience,
        'early_stopping_patience': args.early_stopping_patience,
        'checkpoint_dir': args.checkpoint_dir,
        'log_dir': args.log_dir,
        'experiment_name': args.experiment_name,
        'mlflow_enabled': args.mlflow,
        'dataset': args.dataset,
        'model': args.model,
        'batch_size': args.batch_size,
        'image_size': args.image_size,
        'epochs': args.epochs,
        'dropout': args.dropout,
        'pretrained': args.pretrained,
        'seed': args.seed,
    }
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        classes=classes,
        device=device,
        config=config
    )
    
    # Start training
    trainer.train(args.epochs)
    
    # Export model
    print("\nExporting model...")
    export_path = Path(args.checkpoint_dir) / 'model.onnx'
    trainer.export_for_onnx(str(export_path))
    
    print("\n✅ Training completed successfully!")
    print(f"Best model saved in: {args.checkpoint_dir}")
    print(f"Training logs saved in: {args.log_dir}")


if __name__ == '__main__':
    main()
