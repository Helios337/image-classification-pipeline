import json
import time
from pathlib import Path
from typing import Dict, Tuple, List, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import models
from tqdm import tqdm


class CNNClassifier(nn.Module):
    """
    CNN classifier with configurable architecture.
    Uses ResNet18 backbone with optional pretrained weights.
    """

    def __init__(
        self,
        num_classes: int = 100,
        dropout_rate: float = 0.5,
        pretrained: bool = False
    ):
        super(CNNClassifier, self).__init__()

        if pretrained:
            self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            feature_dim = self.backbone.fc.in_features
            self.backbone.fc = nn.Sequential(
                nn.Linear(feature_dim, 256),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(256, num_classes)
            )
        else:
            self.backbone = models.resnet18(weights=None)
            feature_dim = self.backbone.fc.in_features
            self.backbone.fc = nn.Sequential(
                nn.Linear(feature_dim, 256),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(256, num_classes)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features from the backbone before the classification head."""
        # Remove the final FC layers to get features
        backbone = nn.Sequential(*list(self.backbone.children())[:-1])
        return backbone(x)


class CustomResNet(nn.Module):
    """
    Custom ResNet-like architecture with enhanced features.
    Uses ResNet18 with a custom classification head.
    """

    def __init__(
        self,
        num_classes: int = 100,
        dropout_rate: float = 0.5,
        init_weights: bool = True
    ):
        super(CustomResNet, self).__init__()

        # Use ResNet18 as base
        self.resnet = models.resnet18(weights=None)

        # Replace final FC layer
        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(num_features, num_classes)
        )

        if init_weights:
            self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.resnet(x)


MODEL_CLASSES = {'resnet18': CustomResNet, 'cnn_classifier': CNNClassifier}


def pick_device(name: str = 'auto') -> str:
    """'auto' means an Nvidia card if there is one, then the graphics part of a Mac, then the processor."""
    if name != 'auto':
        return name
    if torch.cuda.is_available():
        return 'cuda'
    return 'mps' if torch.backends.mps.is_available() else 'cpu'


def load_checkpoint(path: str, device: str = 'cpu') -> Tuple[nn.Module, Dict]:
    """
    Rebuild the model that `Trainer` saved.

    Returns the model, ready to predict, and the checkpoint with its `classes` and `image_size`.
    """
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if 'model_state_dict' not in checkpoint:
        raise ValueError(
            f"{path} holds weights without class names. "
            "It was saved by an older version of this project, so train the model again."
        )
    model = MODEL_CLASSES[checkpoint['model_type']](num_classes=len(checkpoint['classes']))
    model.load_state_dict(checkpoint['model_state_dict'])
    return model.to(device).eval(), checkpoint


class EarlyStopping:
    """
    Early stopping to stop training when validation loss stops improving.
    It only decides when to stop. `Trainer` saves the best model.
    """

    def __init__(self, patience: int = 10, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss: float) -> bool:
        if self.best_loss is None or val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop


class Trainer:
    """
    Complete trainer with logging, checkpointing, and validation.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        classes: List[str],
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        config: Optional[Dict] = None
    ):
        self.model = model.to(device)
        self.model_type = next(name for name, cls in MODEL_CLASSES.items() if isinstance(model, cls))
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.classes = classes
        self.device = device
        self.config = config or {}

        # Setup loss, optimizer, scheduler
        label_smoothing = self.config.get('label_smoothing', 0.1)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config.get('learning_rate', 0.001),
            weight_decay=self.config.get('weight_decay', 1e-4)
        )

        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=self.config.get('lr_scheduler_factor', 0.5),
            patience=self.config.get('lr_scheduler_patience', 5)
        )

        # Training state
        self.best_val_acc = -1.0  # Below any real accuracy, so the first epoch is always saved
        self.best_val_loss = float('inf')
        self.current_epoch = 0
        self.training_history: List[Dict] = []

        # Create output directories
        self.checkpoint_dir = Path(self.config.get('checkpoint_dir', 'checkpoints'))
        self.checkpoint_dir.mkdir(exist_ok=True, parents=True)

        self.log_dir = Path(self.config.get('log_dir', 'logs'))
        self.log_dir.mkdir(exist_ok=True, parents=True)

        # Determine best model path
        self.best_model_path = self.checkpoint_dir / 'best_model.pth'

        # MLflow setup if enabled
        self.mlflow_enabled = self.config.get('mlflow_enabled', False)
        if self.mlflow_enabled:
            import mlflow
            mlflow.start_run(run_name=self.config.get('experiment_name', 'experiment'))
            mlflow.log_params(dict(self.config))

    def train_one_epoch(self) -> Dict[str, float]:
        """Train the model for one epoch."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        progress_bar = tqdm(self.train_loader, desc=f'Epoch {self.current_epoch + 1}')

        for batch_idx, (inputs, targets) in enumerate(progress_bar):
            inputs, targets = inputs.to(self.device), targets.to(self.device)

            self.optimizer.zero_grad()

            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)

            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100. * correct / total:.2f}%'
            })

        avg_loss = total_loss / len(self.train_loader)
        accuracy = 100. * correct / total

        return {'loss': avg_loss, 'accuracy': accuracy}

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Validate the model."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        progress_bar = tqdm(self.val_loader, desc='Validation')

        for inputs, targets in progress_bar:
            inputs, targets = inputs.to(self.device), targets.to(self.device)

            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

        avg_loss = total_loss / len(self.val_loader)
        accuracy = 100. * correct / total

        return {'loss': avg_loss, 'accuracy': accuracy}

    def train(self, epochs: int) -> None:
        """Main training loop with validation and early stopping."""
        print(f"Starting training for {epochs} epochs...")
        print(f"Device: {self.device}")
        print(f"Model: {self.model.__class__.__name__}")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        print(f"Validation samples: {len(self.val_loader.dataset)}")
        print(f"Number of classes: {len(self.classes)}")

        # Early stopping (one instance for the whole training run)
        early_stopping = EarlyStopping(
            patience=self.config.get('early_stopping_patience', 10),
            min_delta=0.001
        )

        start_time = time.time()

        for epoch in range(self.current_epoch, epochs):
            self.current_epoch = epoch

            # Train
            train_metrics = self.train_one_epoch()

            # Validate
            val_metrics = self.validate()

            # Update learning rate
            self.scheduler.step(val_metrics['loss'])

            # Save metrics
            epoch_metrics = {
                'epoch': epoch + 1,
                'train_loss': train_metrics['loss'],
                'train_accuracy': train_metrics['accuracy'],
                'val_loss': val_metrics['loss'],
                'val_accuracy': val_metrics['accuracy'],
                'learning_rate': self.optimizer.param_groups[0]['lr']
            }
            self.training_history.append(epoch_metrics)

            # Save best model checkpoint
            if val_metrics['accuracy'] > self.best_val_acc:
                self.best_val_acc = val_metrics['accuracy']
                self.best_val_loss = val_metrics['loss']

                checkpoint = {
                    'epoch': epoch + 1,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_acc': val_metrics['accuracy'],
                    'val_loss': val_metrics['loss'],
                    'classes': list(self.classes),
                    'model_type': self.model_type,
                    'image_size': self.config.get('image_size', 224),
                }
                torch.save(checkpoint, self.best_model_path)
                print(f"  -> New best model saved (val_acc: {self.best_val_acc:.2f}%)")

            # Early stopping check
            if early_stopping(val_metrics['loss']):
                print("Early stopping triggered")
                break

            # MLflow logging
            if self.mlflow_enabled:
                import mlflow
                mlflow.log_metric('train_loss', train_metrics['loss'], step=epoch)
                mlflow.log_metric('train_accuracy', train_metrics['accuracy'], step=epoch)
                mlflow.log_metric('val_loss', val_metrics['loss'], step=epoch)
                mlflow.log_metric('val_accuracy', val_metrics['accuracy'], step=epoch)

            # Print epoch summary
            print(f"\n{'='*60}")
            print(f"Epoch [{epoch + 1}/{epochs}]")
            print(f"  Train Loss: {train_metrics['loss']:.4f} | Train Acc: {train_metrics['accuracy']:.2f}%")
            print(f"  Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['accuracy']:.2f}%")
            print(f"  Learning Rate: {self.optimizer.param_groups[0]['lr']:.6f}")
            print(f"  Best Val Acc: {self.best_val_acc:.2f}%")
            print(f"{'='*60}\n")

        total_time = time.time() - start_time
        hours = int(total_time // 3600)
        minutes = int((total_time % 3600) // 60)
        seconds = int(total_time % 60)

        print(f"\nTraining completed in {hours:02d}:{minutes:02d}:{seconds:02d}")
        print(f"Best validation accuracy: {self.best_val_acc:.2f}%")
        print(f"Best validation loss: {self.best_val_loss:.4f}")

        # Save training history
        history_path = self.log_dir / f'training_history_{int(time.time())}.json'
        with open(history_path, 'w') as f:
            json.dump(self.training_history, f, indent=4)

        # Save config as JSON (no yaml dependency needed)
        config_path = self.log_dir / f'config_{int(time.time())}.json'
        with open(config_path, 'w') as f:
            json.dump(self.config, f, indent=2)

        if self.mlflow_enabled:
            import mlflow
            mlflow.end_run()

        print(f"Training history saved to: {history_path}")
        print(f"Config saved to: {config_path}")

    @torch.no_grad()
    def predict(self, image: torch.Tensor) -> int:
        """Predict class for a single image."""
        self.model.eval()
        image = image.to(self.device)
        outputs = self.model(image.unsqueeze(0))
        _, predicted = outputs.max(1)
        return predicted.item()

    def export_for_onnx(self, output_path: str) -> None:
        """Export model to ONNX format."""
        try:
            self.model.eval()
            image_size = self.config.get('image_size', 224)
            dummy_input = torch.randn(1, 3, image_size, image_size).to(self.device)

            torch.onnx.export(
                self.model,
                dummy_input,
                output_path,
                export_params=True,
                opset_version=18,
                do_constant_folding=True,
                input_names=['input'],
                output_names=['output'],
                dynamic_axes={
                    'input': {0: 'batch_size'},
                    'output': {0: 'batch_size'}
                }
            )
            print(f"Model exported to ONNX: {output_path}")
        except (ModuleNotFoundError, ImportError) as e:
            print(f"ONNX export skipped (optional dep missing): {e}")
        except Exception as e:
            print(f"ONNX export failed: {e}")


if __name__ == '__main__':
    # Test model classes
    print("Creating test model instances...")

    model1 = CustomResNet(num_classes=100)
    print(f"CustomResNet created: {sum(p.numel() for p in model1.parameters()):,} parameters")

    model2 = CNNClassifier(num_classes=100)
    print(f"CNNClassifier created: {sum(p.numel() for p in model2.parameters()):,} parameters")

    print("\nModel classes loaded successfully!")
    print("Available classes:")
    print("  - CustomResNet: Custom ResNet-like architecture")
    print("  - CNNClassifier: Configurable CNN with backbone")
    print("  - Trainer: Complete training loop with logging")
    print("  - EarlyStopping: Early stopping callback")
