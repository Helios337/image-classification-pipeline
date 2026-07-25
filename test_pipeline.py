#!/usr/bin/env python3
"""
Test script to verify the image classification pipeline components.
"""

import sys
from pathlib import Path
import tempfile
import shutil

import torch
import numpy as np
from PIL import Image

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.dataset import (
    ImageFolderDataset, 
    get_train_transforms, 
    get_val_transforms,
    create_dataloaders
)
from src.models import CustomResNet, CNNClassifier, Trainer


def test_transforms():
    """Test the augmentation transforms."""
    print("Testing transforms...")
    
    train_transform = get_train_transforms(64)
    val_transform = get_val_transforms(64)
    
    # Create a test image
    test_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    
    # Test training transform
    train_result = train_transform(image=test_image)
    assert train_result['image'].shape == (3, 64, 64), f"Wrong shape: {train_result['image'].shape}"
    
    # Test validation transform  
    val_result = val_transform(image=test_image)
    assert val_result['image'].shape == (3, 64, 64), f"Wrong shape: {val_result['image'].shape}"
    
    print("✅ Transforms test passed!")


def test_models():
    """Test model creation and forward pass."""
    print("Testing models...")
    
    # Test CustomResNet
    model1 = CustomResNet(num_classes=10, dropout_rate=0.3)
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out1 = model1(x)
    assert out1.shape == (2, 10), f"CustomResNet output shape wrong: {out1.shape}"
    
    # Test CNNClassifier (without pretrained to avoid download)
    model2 = CNNClassifier(num_classes=10, dropout_rate=0.3, pretrained=False)
    with torch.no_grad():
        out2 = model2(x)
    assert out2.shape == (2, 10), f"CNNClassifier output shape wrong: {out2.shape}"
    
    print("✅ Models test passed!")


def test_dataloader():
    """Test dataloader creation with synthetic data."""
    print("Testing dataloader creation...")
    
    # Create temporary directory with fake data
    temp_dir = Path(tempfile.mkdtemp())
    try:
        # Create class directories
        for class_name in ['cat', 'dog', 'bird']:
            class_dir = temp_dir / class_name
            class_dir.mkdir()
            
            # Create a few fake images per class
            for i in range(5):
                img = Image.new('RGB', (64, 64), color=(np.random.randint(0, 255), 
                                                         np.random.randint(0, 255), 
                                                         np.random.randint(0, 255)))
                img.save(class_dir / f'image_{i}.jpg')
        
        # Test dataset creation
        dataset = ImageFolderDataset(root_dir=str(temp_dir))
        assert len(dataset) == 15, f"Expected 15 samples, got {len(dataset)}"
        assert len(dataset.classes) == 3, f"Expected 3 classes, got {len(dataset.classes)}"
        
        # Test dataloaders
        train_loader, val_loader, classes = create_dataloaders(
            data_dir=str(temp_dir),
            batch_size=4,
            image_size=64,
            train_split=0.8,
            num_workers=0,  # Use 0 for testing to avoid multiprocessing issues
            seed=42
        )
        
        assert len(classes) == 3, f"Expected 3 classes, got {len(classes)}"
        # With 15 samples, 80% train = 12, batch size 4 = 3 batches
        # 20% val = 3, batch size 4 = 1 batch (last batch may be smaller)
        assert len(train_loader) >= 2, f"Expected at least 2 train batches, got {len(train_loader)}"
        assert len(val_loader) >= 1, f"Expected at least 1 val batch, got {len(val_loader)}"
        
        print("✅ Dataloader test passed!")
        
    finally:
        # Clean up
        shutil.rmtree(temp_dir)


def test_trainer_components():
    """Test trainer components with dummy data."""
    print("Testing trainer components...")
    
    from torch.utils.data import TensorDataset, DataLoader
    
    # Create dummy data
    train_data = TensorDataset(
        torch.randn(20, 3, 32, 32),
        torch.randint(0, 10, (20,))
    )
    val_data = TensorDataset(
        torch.randn(10, 3, 32, 32),
        torch.randint(0, 10, (10,))
    )
    
    train_loader = DataLoader(train_data, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=4, shuffle=False)
    classes = [str(i) for i in range(10)]
    
    # Create model
    model = CustomResNet(num_classes=10, dropout_rate=0.2)
    
    # Create trainer with minimal config
    config = {
        'learning_rate': 0.001,
        'weight_decay': 1e-4,
        'checkpoint_dir': './test_checkpoints',
        'log_dir': './test_logs',
        'experiment_name': 'test_experiment',
        'mlflow_enabled': False,
        'early_stopping_patience': 3,
    }
    
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        classes=classes,
        device='cpu',
        config=config
    )
    
    # Test one epoch
    trainer.train(epochs=2)
    
    # Clean up test directories
    shutil.rmtree('./test_checkpoints', ignore_errors=True)
    shutil.rmtree('./test_logs', ignore_errors=True)
    
    print("✅ Trainer components test passed!")


def main():
    """Run all tests."""
    print("Running image classification pipeline tests...\n")
    
    try:
        test_transforms()
        test_models()
        test_dataloader()
        test_trainer_components()
        
        print("\n🎉 All tests passed! The pipeline is ready.")
        return 0
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())