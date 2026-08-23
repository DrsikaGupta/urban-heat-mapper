"""
Segmentation Model Definitions
Supports U-Net, SegFormer, and DeepLabV3+ architectures
"""

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from typing import Optional


def create_segmentation_model(
    architecture: str = "segformer",
    backbone: str = "mit_b2",
    num_classes: int = 5,
    pretrained: bool = True,
    in_channels: int = 3,
    activation: Optional[str] = None
) -> nn.Module:
    """
    Create a semantic segmentation model.
    
    Args:
        architecture: Model architecture ('unet', 'segformer', 'deeplabv3', 'fpn', 'linknet')
        backbone: Encoder backbone name
        num_classes: Number of output classes
        pretrained: Whether to use pretrained weights
        in_channels: Number of input channels (3 for RGB, more for multispectral)
        activation: Activation function for output (None, 'sigmoid', 'softmax')
    
    Returns:
        PyTorch segmentation model
    
    Raises:
        ValueError: If architecture or backbone is not supported
    """
    
    # Map architecture names to SMP classes
    arch_map = {
        'unet': smp.Unet,
        'unetplusplus': smp.UnetPlusPlus,
        'manet': smp.MAnet,
        'linknet': smp.Linknet,
        'fpn': smp.FPN,
        'pspnet': smp.PSPNet,
        'deeplabv3': smp.DeepLabV3,
        'deeplabv3plus': smp.DeepLabV3Plus,
        'pan': smp.PAN,
        'segformer': smp.Segformer,
    }
    
    if architecture.lower() not in arch_map:
        raise ValueError(
            f"Architecture '{architecture}' not supported. "
            f"Available options: {list(arch_map.keys())}"
        )
    
    # Handle special cases for backbones
    if architecture.lower() == 'segformer':
        # SegFormer uses MIT backbones
        valid_backbones = ['mit_b0', 'mit_b1', 'mit_b2', 'mit_b3', 'mit_b4', 'mit_b5']
        if backbone not in valid_backbones:
            print(f"Warning: Backbone '{backbone}' may not be valid for SegFormer.")
            print(f"Suggested backbones: {valid_backbones}")
    elif architecture.lower() in ['unet', 'unetplusplus', 'manet', 'linknet', 'fpn', 'pspnet', 'deeplabv3', 'deeplabv3plus', 'pan']:
        # These use standard backbones (resnet, efficientnet, etc.)
        pass
    
    # Create model
    model_class = arch_map[architecture.lower()]
    
    try:
        model = model_class(
            encoder_name=backbone,
            encoder_weights="imagenet" if pretrained else None,
            in_channels=in_channels,
            classes=num_classes,
            activation=activation
        )
    except Exception as e:
        print(f"Error creating model with backbone '{backbone}': {e}")
        print("Trying with default backbone...")
        
        # Fallback to common backbones
        if architecture.lower() == 'segformer':
            backbone = 'mit_b0'  # Smallest SegFormer backbone
        else:
            backbone = 'resnet34'  # Common fallback
        
        model = model_class(
            encoder_name=backbone,
            encoder_weights="imagenet" if pretrained else None,
            in_channels=in_channels,
            classes=num_classes,
            activation=activation
        )
    
    return model


def get_model_info(architecture: str, backbone: str) -> dict:
    """
    Get information about available models and backbones.
    
    Args:
        architecture: Model architecture name
        backbone: Encoder backbone name
    
    Returns:
        Dictionary with model information
    """
    info = {
        'architectures': [
            'unet', 'unetplusplus', 'manet', 'linknet', 'fpn',
            'pspnet', 'deeplabv3', 'deeplabv3plus', 'pan', 'segformer'
        ],
        'recommended_backbones': {
            'unet': ['resnet34', 'resnet50', 'efficientnet-b0', 'efficientnet-b3'],
            'segformer': ['mit_b0', 'mit_b1', 'mit_b2', 'mit_b3'],
            'deeplabv3plus': ['resnet50', 'resnet101', 'efficientnet-b4'],
            'fpn': ['resnet34', 'resnet50', 'efficientnet-b3']
        },
        'input_channels': {
            'rgb': 3,
            'rgb_nir': 4,
            'multispectral': 6  # Depends on satellite sensor
        }
    }
    
    if architecture in info['recommended_backbones']:
        info['current_recommendation'] = info['recommended_backbones'][architecture]
    else:
        info['current_recommendation'] = ['resnet34', 'resnet50']
    
    return info


class DiceLoss(nn.Module):
    """
    Dice Loss for semantic segmentation.
    Particularly effective for imbalanced class distributions.
    """
    
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute Dice loss.
        
        Args:
            pred: Predicted probabilities (B, C, H, W)
            target: Ground truth masks (B, H, W) with class indices
        
        Returns:
            Dice loss value
        """
        # Convert target to one-hot encoding
        num_classes = pred.shape[1]
        target_one_hot = nn.functional.one_hot(target, num_classes)
        target_one_hot = target_one_hot.permute(0, 3, 1, 2).float()
        
        # Apply softmax to predictions if needed
        if pred.min() < 0 or pred.max() > 1:
            pred = nn.functional.softmax(pred, dim=1)
        
        # Calculate Dice coefficient for each class
        intersection = (pred * target_one_hot).sum(dim=(2, 3))
        union = pred.sum(dim=(2, 3)) + target_one_hot.sum(dim=(2, 3))
        
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1.0 - dice.mean()
        
        return dice_loss


class CombinedLoss(nn.Module):
    """
    Combined Cross-Entropy and Dice Loss.
    Provides balanced optimization for segmentation tasks.
    """
    
    def __init__(self, ce_weight: float = 0.5, dice_weight: float = 0.5):
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ce_loss = nn.CrossEntropyLoss()
        self.dice_loss = DiceLoss()
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute combined loss.
        
        Args:
            pred: Predicted logits (B, C, H, W)
            target: Ground truth masks (B, H, W)
        
        Returns:
            Combined loss value
        """
        ce = self.ce_loss(pred, target)
        dice = self.dice_loss(pred, target)
        return self.ce_weight * ce + self.dice_weight * dice


if __name__ == "__main__":
    # Test model creation
    print("Testing model creation...")
    
    # Test SegFormer
    model = create_segmentation_model(
        architecture='segformer',
        backbone='mit_b0',
        num_classes=5,
        pretrained=False
    )
    print(f"SegFormer created successfully")
    
    # Test U-Net
    model = create_segmentation_model(
        architecture='unet',
        backbone='resnet34',
        num_classes=5,
        pretrained=False
    )
    print(f"U-Net created successfully")
    
    # Print model info
    info = get_model_info('segformer', 'mit_b2')
    print(f"\nAvailable architectures: {info['architectures']}")
    print(f"Recommended backbones for SegFormer: {info['recommended_backbones']['segformer']}")
