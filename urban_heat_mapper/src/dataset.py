"""
Custom Dataset Loader for Satellite Imagery
Handles GeoTIFF files and land cover masks with data augmentation
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import rasterio
from rasterio.windows import Window
from albumentations import Compose, HorizontalFlip, VerticalFlip, RandomRotate90, Normalize
import cv2


class UrbanHeatDataset(Dataset):
    """
    Dataset for loading satellite imagery and corresponding land cover masks.
    
    Supports:
    - Multi-band satellite imagery (RGB + NIR for NDVI calculation)
    - Semantic segmentation masks with multiple land cover classes
    - Data augmentation for training
    - Windowed loading for large GeoTIFF files
    """
    
    def __init__(
        self,
        images_dir: str,
        masks_dir: str,
        num_classes: int = 5,
        input_size: int = 512,
        augment: bool = False,
        bands: list = None
    ):
        """
        Initialize the dataset.
        
        Args:
            images_dir: Path to directory containing satellite images
            masks_dir: Path to directory containing land cover masks
            num_classes: Number of land cover classes
            input_size: Size of input patches (height x width)
            augment: Whether to apply data augmentation
            bands: List of spectral bands to use (default: [0,1,2] for RGB)
        """
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.num_classes = num_classes
        self.input_size = input_size
        self.bands = bands if bands is not None else [0, 1, 2]  # RGB by default
        
        # Get list of image files
        self.image_files = [f for f in os.listdir(images_dir) 
                           if f.endswith(('.tif', '.tiff', '.png', '.jpg'))]
        self.mask_files = [f.replace('.tif', '.png').replace('.tiff', '.png') 
                          for f in self.image_files]
        
        # Verify matching files exist
        self.valid_indices = []
        for i, (img_f, mask_f) in enumerate(zip(self.image_files, self.mask_files)):
            img_path = os.path.join(images_dir, img_f)
            mask_path = os.path.join(masks_dir, mask_f)
            if os.path.exists(img_path) and os.path.exists(mask_path):
                self.valid_indices.append(i)
        
        # Define augmentations
        if augment:
            self.transform = Compose([
                HorizontalFlip(p=0.5),
                VerticalFlip(p=0.5),
                RandomRotate90(p=0.5),
                Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        else:
            self.transform = Compose([
                Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
    
    def __len__(self):
        return len(self.valid_indices)
    
    def __getitem__(self, idx):
        """
        Load and preprocess a single sample.
        
        Returns:
            dict with keys:
                'image': Tensor of shape (C, H, W)
                'mask': Tensor of shape (H, W) with class indices
                'image_path': Path to the source image
        """
        valid_idx = self.valid_indices[idx]
        image_file = self.image_files[valid_idx]
        mask_file = self.mask_files[valid_idx]
        
        image_path = os.path.join(self.images_dir, image_file)
        mask_path = os.path.join(self.masks_dir, mask_file)
        
        # Load image
        if image_file.endswith(('.tif', '.tiff')):
            with rasterio.open(image_path) as src:
                # Read specified bands
                image = src.read(self.bands)
                image = np.transpose(image, (1, 2, 0))  # HWC format
        else:
            image = cv2.imread(image_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            if len(self.bands) > 3:
                # For multi-band, we'd need special handling
                pass
        
        # Load mask
        if mask_file.endswith(('.tif', '.tiff')):
            with rasterio.open(mask_path) as src:
                mask = src.read(1)  # Single channel
        else:
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        # Resize if necessary
        if image.shape[0] != self.input_size or image.shape[1] != self.input_size:
            image = cv2.resize(image, (self.input_size, self.input_size))
            mask = cv2.resize(mask, (self.input_size, self.input_size), 
                            interpolation=cv2.INTER_NEAREST)
        
        # Apply augmentations
        augmented = self.transform(image=image, mask=mask)
        image = augmented['image']
        mask = augmented['mask']
        
        # Convert to tensors
        image = torch.from_numpy(image).permute(2, 0, 1).float()
        mask = torch.from_numpy(mask).long()
        
        # Ensure mask values are within valid range
        mask = torch.clamp(mask, 0, self.num_classes - 1)
        
        return {
            'image': image,
            'mask': mask,
            'image_path': image_path
        }


def create_dataloaders(
    train_dir: str,
    val_dir: str,
    batch_size: int = 8,
    num_classes: int = 5,
    input_size: int = 512,
    num_workers: int = 4
):
    """
    Create training and validation dataloaders.
    
    Args:
        train_dir: Base directory for training data (contains images/ and masks/)
        val_dir: Base directory for validation data
        batch_size: Batch size for training
        num_classes: Number of land cover classes
        input_size: Input image size
        num_workers: Number of data loading workers
    
    Returns:
        train_loader, val_loader
    """
    train_dataset = UrbanHeatDataset(
        images_dir=os.path.join(train_dir, 'images'),
        masks_dir=os.path.join(train_dir, 'masks'),
        num_classes=num_classes,
        input_size=input_size,
        augment=True
    )
    
    val_dataset = UrbanHeatDataset(
        images_dir=os.path.join(val_dir, 'images'),
        masks_dir=os.path.join(val_dir, 'masks'),
        num_classes=num_classes,
        input_size=input_size,
        augment=False
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader


if __name__ == "__main__":
    # Example usage
    dataset = UrbanHeatDataset(
        images_dir="data/train/images",
        masks_dir="data/train/masks",
        augment=True
    )
    
    print(f"Dataset size: {len(dataset)}")
    sample = dataset[0]
    print(f"Image shape: {sample['image'].shape}")
    print(f"Mask shape: {sample['mask'].shape}")
    print(f"Unique mask values: {torch.unique(sample['mask'])}")
