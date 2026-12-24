from pathlib import Path
from typing import Tuple, Optional, List, Dict, Callable
import albumentations as A
from albumentations.pytorch import ToTensorV2
import torch
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision
import numpy as np
from PIL import Image


class ImageFolderDataset(Dataset):
    """Custom dataset for image folder structure (class folders)."""
    
    def __init__(
        self,
        root_dir: str,
        transform: Optional[Callable] = None,
        extensions: Tuple[str, ...] = ('.jpg', '.jpeg', '.png', '.bmp')
    ):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.extensions = extensions
        self.classes: List[str] = []
        self.class_to_idx: Dict[str, int] = {}
        self.samples: List[Tuple[Path, int]] = []
        
        self._find_classes()
        self._make_dataset()
    
    def _find_classes(self) -> None:
        self.classes = sorted([d.name for d in self.root_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}
    
    def _make_dataset(self) -> None:
        for class_name in self.classes:
            class_dir = self.root_dir / class_name
            class_idx = self.class_to_idx[class_name]
            for ext in self.extensions:
                for img_path in sorted(class_dir.glob(f'*{ext}')):
                    self.samples.append((img_path, class_idx))
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        image = np.array(image)
        
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']
        
        return image, label


class AlbumentationsTransform:
    """
    Lets torchvision datasets use an albumentations pipeline.
    A class, not a lambda, because worker processes on macOS and Windows have to pickle it.
    """

    def __init__(self, transform: A.Compose):
        self.transform = transform

    def __call__(self, image: Image.Image) -> torch.Tensor:
        return self.transform(image=np.array(image.convert('RGB')))['image']


def get_train_transforms(image_size: int = 224) -> A.Compose:
    """Training augmentations with albumentations."""
    return A.Compose([
        A.Resize(image_size, image_size),
        A.HorizontalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.0625,
            scale_limit=0.1,
            rotate_limit=15,
            p=0.5
        ),
        A.OneOf([
            A.GaussNoise(std_range=(0.1, 0.2), p=0.5),
            A.GaussianBlur(blur_limit=3, p=0.5),
            A.MotionBlur(blur_limit=3, p=0.5),
        ], p=0.3),
        A.OneOf([
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=0.5
            ),
            A.HueSaturationValue(
                hue_shift_limit=20,
                sat_shift_limit=30,
                val_shift_limit=20,
                p=0.5
            ),
        ], p=0.3),
        A.CoarseDropout(
            num_holes_range=(1, 8),
            hole_height_range=(8, 16),
            hole_width_range=(8, 16),
            fill=0,
            p=0.3
        ),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2(),
    ])


def get_val_transforms(image_size: int = 224) -> A.Compose:
    """Validation/test transforms (no augmentation)."""
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2(),
    ])


def _loader_options(num_workers: int) -> Dict:
    """Keep worker processes alive between epochs, because starting them is slow on macOS and Windows."""
    return {
        'num_workers': num_workers,
        'persistent_workers': num_workers > 0,
        'pin_memory': torch.cuda.is_available(),
    }


def create_dataloaders(
    data_dir: str,
    batch_size: int = 32,
    image_size: int = 224,
    train_split: float = 0.8,
    num_workers: int = 4,
    seed: int = 42
) -> Tuple[DataLoader, DataLoader, List[str]]:
    """Create train and validation dataloaders from image folder."""
    
    # Two datasets over the same files, so that only the training images are augmented.
    train_images = ImageFolderDataset(root_dir=data_dir, transform=get_train_transforms(image_size))
    val_images = ImageFolderDataset(root_dir=data_dir, transform=get_val_transforms(image_size))
    
    classes = train_images.classes
    
    train_size = int(train_split * len(train_images))
    order = torch.randperm(len(train_images), generator=torch.Generator().manual_seed(seed)).tolist()
    train_dataset = Subset(train_images, order[:train_size])
    val_dataset = Subset(val_images, order[train_size:])
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        **_loader_options(num_workers)
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        **_loader_options(num_workers)
    )
    
    return train_loader, val_loader, classes


def load_cifar100(
    data_dir: str,
    batch_size: int = 32,
    image_size: int = 32,
    num_workers: int = 4
) -> Tuple[DataLoader, DataLoader, List[str]]:
    """Load CIFAR-100 dataset with torchvision."""
    
    train_transform = get_train_transforms(image_size)
    val_transform = get_val_transforms(image_size)
    
    train_dataset = torchvision.datasets.CIFAR100(
        root=data_dir,
        train=True,
        download=True,
        transform=AlbumentationsTransform(train_transform)
    )
    
    val_dataset = torchvision.datasets.CIFAR100(
        root=data_dir,
        train=False,
        download=True,
        transform=AlbumentationsTransform(val_transform)
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        **_loader_options(num_workers)
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        **_loader_options(num_workers)
    )
    
    classes = train_dataset.classes
    
    return train_loader, val_loader, classes


def load_food101(
    data_dir: str,
    batch_size: int = 32,
    image_size: int = 224,
    num_workers: int = 4
) -> Tuple[DataLoader, DataLoader, List[str]]:
    """Load Food-101 dataset with torchvision."""
    
    train_transform = get_train_transforms(image_size)
    val_transform = get_val_transforms(image_size)
    
    train_dataset = torchvision.datasets.Food101(
        root=data_dir,
        split='train',
        download=True,
        transform=AlbumentationsTransform(train_transform)
    )
    
    val_dataset = torchvision.datasets.Food101(
        root=data_dir,
        split='test',
        download=True,
        transform=AlbumentationsTransform(val_transform)
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        **_loader_options(num_workers)
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        **_loader_options(num_workers)
    )
    
    classes = train_dataset.classes
    
    return train_loader, val_loader, classes


if __name__ == '__main__':
    print("Dataset module loaded successfully")
    print("Available datasets: custom folder, CIFAR-100, Food-101")
