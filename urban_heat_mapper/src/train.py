"""
Training Pipeline for Semantic Segmentation Model
Includes training loop, validation, and checkpointing
"""

import os
import time
import yaml
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, ReduceLROnPlateau
from tqdm import tqdm
import numpy as np
from typing import Dict, Optional, Tuple
import matplotlib.pyplot as plt

from .model import create_segmentation_model, CombinedLoss, DiceLoss
from .dataset import create_dataloaders


class EarlyStopping:
    """Early stopping to halt training when validation loss stops improving."""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
    
    def __call__(self, val_loss: float) -> bool:
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
        return self.early_stop


def calculate_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int
) -> Dict[str, float]:
    """
    Calculate segmentation metrics (IoU, Accuracy, F1-Score).
    
    Args:
        predictions: Predicted class indices (B, H, W)
        targets: Ground truth class indices (B, H, W)
        num_classes: Number of classes
    
    Returns:
        Dictionary with metrics
    """
    # Flatten tensors
    pred_flat = predictions.view(-1)
    target_flat = targets.view(-1)
    
    # Overall accuracy
    accuracy = (pred_flat == target_flat).sum().item() / target_flat.numel()
    
    # Per-class IoU
    ious = []
    f1_scores = []
    for cls in range(num_classes):
        pred_cls = (pred_flat == cls)
        target_cls = (target_flat == cls)
        
        intersection = (pred_cls & target_cls).sum().item()
        union = (pred_cls | target_cls).sum().item()
        
        if union == 0:
            iou = float('nan')
        else:
            iou = intersection / union
        ious.append(iou)
        
        # F1 Score
        tp = intersection
        fp = (pred_cls & ~target_cls).sum().item()
        fn = (~pred_cls & target_cls).sum().item()
        
        if tp + 0.5 * (fp + fn) == 0:
            f1 = float('nan')
        else:
            f1 = tp / (tp + 0.5 * (fp + fn))
        f1_scores.append(f1)
    
    # Mean IoU (ignoring NaNs)
    mean_iou = np.nanmean(ious)
    mean_f1 = np.nanmean(f1_scores)
    
    return {
        'accuracy': accuracy,
        'mean_iou': mean_iou,
        'mean_f1': mean_f1,
        'per_class_iou': ious,
        'per_class_f1': f1_scores
    }


def train_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_classes: int
) -> Tuple[float, Dict[str, float]]:
    """
    Train model for one epoch.
    
    Returns:
        Average loss and metrics for the epoch
    """
    model.train()
    total_loss = 0.0
    all_predictions = []
    all_targets = []
    
    pbar = tqdm(dataloader, desc='Training')
    for batch in pbar:
        images = batch['image'].to(device)
        masks = batch['mask'].to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(images)
        
        # Compute loss
        loss = criterion(outputs, masks)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * images.size(0)
        
        # Get predictions
        predictions = outputs.argmax(dim=1).detach().cpu()
        all_predictions.append(predictions)
        all_targets.append(masks.detach().cpu())
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    # Calculate metrics
    all_predictions = torch.cat(all_predictions, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    metrics = calculate_metrics(all_predictions, all_targets, num_classes)
    
    avg_loss = total_loss / len(dataloader.dataset)
    
    return avg_loss, metrics


@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int
) -> Tuple[float, Dict[str, float]]:
    """
    Validate model on validation dataset.
    
    Returns:
        Average loss and metrics for validation
    """
    model.eval()
    total_loss = 0.0
    all_predictions = []
    all_targets = []
    
    pbar = tqdm(dataloader, desc='Validating')
    for batch in pbar:
        images = batch['image'].to(device)
        masks = batch['mask'].to(device)
        
        # Forward pass
        outputs = model(images)
        
        # Compute loss
        loss = criterion(outputs, masks)
        
        total_loss += loss.item() * images.size(0)
        
        # Get predictions
        predictions = outputs.argmax(dim=1).detach().cpu()
        all_predictions.append(predictions)
        all_targets.append(masks.detach().cpu())
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    # Calculate metrics
    all_predictions = torch.cat(all_predictions, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    metrics = calculate_metrics(all_predictions, all_targets, num_classes)
    
    avg_loss = total_loss / len(dataloader.dataset)
    
    return avg_loss, metrics


def train_model(
    config_path: str = "config.yaml",
    resume: Optional[str] = None
) -> nn.Module:
    """
    Main training function.
    
    Args:
        config_path: Path to configuration YAML file
        resume: Path to checkpoint to resume training from
    
    Returns:
        Trained model
    """
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Set device
    device = torch.device(config['training']['device'] if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create dataloaders
    train_loader, val_loader = create_dataloaders(
        train_dir=config['data']['train_images'].rsplit('/', 2)[0],
        val_dir=config['data']['val_images'].rsplit('/', 2)[0],
        batch_size=config['training']['batch_size'],
        num_classes=config['model']['num_classes'],
        input_size=config['model']['input_size']
    )
    
    # Create model
    model = create_segmentation_model(
        architecture=config['model']['architecture'],
        backbone=config['model']['backbone'],
        num_classes=config['model']['num_classes'],
        pretrained=config['model']['pretrained']
    ).to(device)
    
    # Loss function
    criterion = CombinedLoss(ce_weight=0.5, dice_weight=0.5)
    
    # Optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay']
    )
    
    # Learning rate scheduler
    scheduler_type = config['training']['scheduler']
    if scheduler_type == 'cosine':
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=config['training']['num_epochs'],
            eta_min=1e-6
        )
    elif scheduler_type == 'step':
        scheduler = StepLR(optimizer, step_size=10, gamma=0.1)
    elif scheduler_type == 'reduce_lr_on_plateau':
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    else:
        scheduler = None
    
    # Early stopping
    early_stopping = EarlyStopping(
        patience=config['training']['early_stopping_patience']
    )
    
    # Resume from checkpoint if specified
    start_epoch = 0
    best_val_loss = float('inf')
    
    if resume and os.path.exists(resume):
        checkpoint = torch.load(resume)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint['best_val_loss']
        print(f"Resumed training from epoch {start_epoch}")
    
    # Training loop
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_iou': [],
        'val_iou': [],
        'learning_rates': []
    }
    
    print(f"\nStarting training for {config['training']['num_epochs']} epochs...")
    print("=" * 60)
    
    for epoch in range(start_epoch, config['training']['num_epochs']):
        start_time = time.time()
        
        # Training
        train_loss, train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, device,
            config['model']['num_classes']
        )
        
        # Validation
        val_loss, val_metrics = validate(
            model, val_loader, criterion, device,
            config['model']['num_classes']
        )
        
        # Update learning rate
        if scheduler is not None:
            if scheduler_type == 'reduce_lr_on_plateau':
                scheduler.step(val_loss)
            else:
                scheduler.step()
        
        current_lr = optimizer.param_groups[0]['lr']
        
        # Record history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_iou'].append(train_metrics['mean_iou'])
        history['val_iou'].append(val_metrics['mean_iou'])
        history['learning_rates'].append(current_lr)
        
        # Print epoch summary
        epoch_time = time.time() - start_time
        print(f"\nEpoch {epoch+1}/{config['training']['num_epochs']} ({epoch_time:.1f}s)")
        print(f"  Train Loss: {train_loss:.4f} | Train IoU: {train_metrics['mean_iou']:.4f}")
        print(f"  Val Loss:   {val_loss:.4f} | Val IoU:   {val_metrics['mean_iou']:.4f}")
        print(f"  Learning Rate: {current_lr:.6f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_loss': best_val_loss,
                'config': config
            }, os.path.join(config['output']['model_dir'], 'best_model.pth'))
            print(f"  ✓ Saved best model (Val Loss: {best_val_loss:.4f})")
        
        # Check early stopping
        if early_stopping(val_loss):
            print(f"\nEarly stopping triggered at epoch {epoch+1}")
            break
    
    # Plot training history
    plot_training_history(history, config['output']['logs_dir'])
    
    print("\n" + "=" * 60)
    print("Training completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Best validation IoU: {max(history['val_iou']):.4f}")
    
    return model


def plot_training_history(history: Dict[str, list], output_dir: str):
    """Plot and save training history."""
    os.makedirs(output_dir, exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Loss curves
    axes[0, 0].plot(history['train_loss'], label='Train Loss', marker='o')
    axes[0, 0].plot(history['val_loss'], label='Val Loss', marker='s')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # IoU curves
    axes[0, 1].plot(history['train_iou'], label='Train IoU', marker='o')
    axes[0, 1].plot(history['val_iou'], label='Val IoU', marker='s')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Mean IoU')
    axes[0, 1].set_title('Training and Validation IoU')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Learning rate
    axes[1, 0].plot(history['learning_rates'], label='Learning Rate', marker='o')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Learning Rate')
    axes[1, 0].set_title('Learning Rate Schedule')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_yscale('log')
    
    # Loss vs IoU
    axes[1, 1].scatter(history['val_loss'], history['val_iou'], alpha=0.6)
    axes[1, 1].set_xlabel('Validation Loss')
    axes[1, 1].set_ylabel('Validation IoU')
    axes[1, 1].set_title('Validation Loss vs IoU')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_history.png'), dpi=150)
    plt.close()
    
    # Save history as numpy file
    np.save(os.path.join(output_dir, 'training_history.npy'), history)
    
    print(f"Training history plots saved to {output_dir}")


if __name__ == "__main__":
    # Run training
    train_model(config_path="config.yaml")
