#!/usr/bin/env python3
"""
Test script to verify the image classification pipeline components.
"""

import json
import os
import subprocess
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
from src.models import CustomResNet, CNNClassifier, Trainer, load_checkpoint

ROOT = Path(__file__).resolve().parent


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


def _write_colour_folders(root: Path, per_class: int = 10) -> None:
    """Three easy classes: noisy red, green and blue squares."""
    rng = np.random.RandomState(0)
    for name, colour in {'blue': (40, 40, 200), 'green': (40, 200, 40), 'red': (200, 40, 40)}.items():
        (root / name).mkdir(parents=True)
        for i in range(per_class):
            pixels = np.clip(np.array(colour) + rng.randint(-40, 40, (64, 64, 3)), 0, 255)
            Image.fromarray(pixels.astype(np.uint8)).save(root / name / f'{i}.png')


def test_custom_data_is_augmented():
    """Training images are augmented and validation images are not."""
    print("Testing augmentation of custom data...")
    with tempfile.TemporaryDirectory() as temp_dir:
        _write_colour_folders(Path(temp_dir) / 'images')
        train_loader, val_loader, _ = create_dataloaders(
            str(Path(temp_dir) / 'images'), image_size=64, num_workers=0
        )
        train, val = train_loader.dataset, val_loader.dataset
        assert not all(torch.equal(train[0][0], train[0][0]) for _ in range(20)), "Training images never change"
        assert all(torch.equal(val[0][0], val[0][0]) for _ in range(20)), "Validation images must not change"
        assert not set(train.indices) & set(val.indices), "An image is in both sets"
    print("✅ Custom data augmentation test passed!")


def test_train_then_load():
    """Train from the command line, then load the model in every place that uses it."""
    print("Testing train, evaluate and serve...")
    with tempfile.TemporaryDirectory() as temp_dir:
        temp = Path(temp_dir)
        _write_colour_folders(temp / 'images')
        # Two workers for one of them, because that is what breaks when a transform cannot be pickled.
        for model_name, workers in (('resnet18', '2'), ('cnn_classifier', '0')):
            checkpoints, outputs = temp / model_name, temp / f'{model_name}_out'
            subprocess.run(
                [sys.executable, 'train.py', '--dataset', 'custom', '--data-dir', str(temp / 'images'),
                 '--model', model_name, '--epochs', '2', '--batch-size', '8', '--image-size', '64',
                 '--num-workers', workers, '--device', 'cpu', '--checkpoint-dir', str(checkpoints),
                 '--log-dir', str(temp / 'logs')],
                cwd=ROOT, check=True, capture_output=True, text=True, timeout=300,
            )
            best = checkpoints / 'best_model.pth'
            _, checkpoint = load_checkpoint(str(best))
            assert checkpoint['classes'] == ['blue', 'green', 'red'], "Class names were lost"

            result = subprocess.run(
                [sys.executable, str(ROOT / 'hermes_agent.py'), '--checkpoint', str(best), '--dataset', 'custom',
                 '--data-dir', str(temp / 'images'), '--output-dir', str(outputs)],
                cwd=temp, check=False, capture_output=True, text=True, timeout=300,
            )
            assert result.returncode == 0, result.stderr[-1500:]
            predictions = json.loads((outputs / 'predictions.json').read_text())
            assert [p['image_id'] for p in predictions] == list(range(6)), "Image numbers are wrong"
            report = json.loads((outputs / 'classification_report.json').read_text())
            right = [p['predicted_class'] == p['true_class'] for p in predictions]
            assert abs(report['accuracy'] - sum(right) / 6) < 1e-6, "The report does not match the predictions"
            assert (outputs / 'confusion_matrix.png').stat().st_size > 1000, "No confusion matrix"

            check = (
                "import sys; from fastapi.testclient import TestClient; import server\n"
                "with TestClient(server.app) as c:\n"
                "    assert c.get('/health').json()['model_loaded'], 'server did not load the model'\n"
                "    r = c.post('/predict', files={'file': ('a.png', open(sys.argv[1], 'rb'), 'image/png')})\n"
                "    assert r.status_code == 200, r.text\n"
                "    assert r.json()['predicted_class'] in ('blue', 'green', 'red'), r.text\n"
                "    assert 'What is in this picture?' in c.get('/').text, 'no upload page'\n"
                "    r = c.post('/predict', files={'file': ('a.png', b'not a picture', 'image/png')})\n"
                "    assert r.status_code == 400, r.text\n"
            )
            result = subprocess.run(
                [sys.executable, '-c', check, str(temp / 'images' / 'red' / '0.png')],
                cwd=ROOT, env={**os.environ, 'MODEL_PATH': str(best)},
                capture_output=True, text=True, timeout=120,
            )
            assert result.returncode == 0, result.stderr[-1500:]
    print("✅ Train, evaluate and serve test passed!")


def test_server_turns_phone_photos():
    """A phone saves a photo sideways with a note about how to turn it. The model must see it upright."""
    print("Testing phone photos and a missing model...")
    check = (
        "import io, torch, server\n"
        "from PIL import Image\n"
        "from fastapi.testclient import TestClient\n"
        "from src.dataset import get_val_transforms\n"
        "seen = []\n"
        "def model(x):\n"
        "    seen.append(x[0]); return torch.zeros(1, 2)\n"
        "upright = Image.new('RGB', (40, 80), 'black'); upright.paste('white', (0, 0, 40, 40))\n"
        "note = Image.Exif(); note[0x0112] = 6\n"
        "photo = io.BytesIO(); upright.rotate(90, expand=True).save(photo, 'JPEG', exif=note)\n"
        "with TestClient(server.app) as c:\n"
        "    send = lambda: c.post('/predict', files={'file': ('a.jpg', photo.getvalue(), 'image/jpeg')})\n"
        "    assert send().status_code == 503, 'a missing model must be a clear error'\n"
        "    server.app.state.model, server.app.state.classes = model, ['a', 'b']\n"
        "    server.app.state.transform = get_val_transforms(32)\n"
        "    assert send().status_code == 200\n"
        "assert seen[0][:, :14].mean() > 1 > -1 > seen[0][:, 18:].mean(), 'the photo is not upright'\n"
    )
    result = subprocess.run(
        [sys.executable, '-c', check], cwd=ROOT, env={**os.environ, 'MODEL_PATH': 'missing.pth'},
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr[-1500:]
    print("✅ Phone photo test passed!")


def test_builtin_dataset_transform_works_with_workers():
    """CIFAR-100 and Food-101 transforms reach worker processes on macOS and Windows."""
    print("Testing dataset transforms with workers...")
    import pickle
    from src.dataset import AlbumentationsTransform
    transform = pickle.loads(pickle.dumps(AlbumentationsTransform(get_val_transforms(32))))
    assert transform(Image.new('RGB', (40, 40))).shape == (3, 32, 32)
    print("✅ Worker transform test passed!")


def main():
    """Run all tests."""
    print("Running image classification pipeline tests...\n")
    
    try:
        test_transforms()
        test_models()
        test_dataloader()
        test_trainer_components()
        test_builtin_dataset_transform_works_with_workers()
        test_custom_data_is_augmented()
        test_server_turns_phone_photos()
        test_train_then_load()

        print("\n🎉 All tests passed! The pipeline is ready.")
        return 0
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
