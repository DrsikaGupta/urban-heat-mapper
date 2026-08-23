"""
Inference Module for Land Cover Prediction
Handles loading trained models and generating predictions on new imagery
"""

import os
import torch
import numpy as np
import rasterio
from rasterio.windows import Window
import cv2
from typing import Optional, Tuple, Dict
from tqdm import tqdm
from albumentations import Compose, Normalize

from .model import create_segmentation_model


class LandCoverPredictor:
    """
    Predictor class for land cover segmentation.
    
    Handles:
    - Loading trained models
    - Processing large GeoTIFF files with sliding window inference
    - Generating land cover predictions
    - Saving prediction results
    """
    
    def __init__(
        self,
        model_path: str,
        config: Dict,
        device: Optional[str] = None
    ):
        """
        Initialize the predictor.
        
        Args:
            model_path: Path to trained model checkpoint
            config: Model configuration dictionary
            device: Device to run inference on ('cuda', 'cpu', or None for auto)
        """
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.config = config
        self.num_classes = config['model']['num_classes']
        self.input_size = config['model']['input_size']
        
        # Load model
        self.model = self._load_model(model_path)
        self.model.to(self.device)
        self.model.eval()
        
        # Define normalization transform
        self.transform = Compose([
            Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        # Class names
        self.class_names = {
            v: k for k, v in config['classes'].items()
        }
    
    def _load_model(self, model_path: str) -> torch.nn.Module:
        """Load trained model from checkpoint."""
        checkpoint = torch.load(model_path, map_location=self.device)
        
        model = create_segmentation_model(
            architecture=self.config['model']['architecture'],
            backbone=self.config['model']['backbone'],
            num_classes=self.config['model']['num_classes'],
            pretrained=False
        )
        
        model.load_state_dict(checkpoint['model_state_dict'])
        
        print(f"Loaded model from {model_path}")
        print(f"Best validation loss: {checkpoint.get('best_val_loss', 'N/A')}")
        
        return model
    
    def preprocess_image(self, image: np.ndarray) -> torch.Tensor:
        """
        Preprocess image for model input.
        
        Args:
            image: Input image (H, W, C) in RGB format
        
        Returns:
            Preprocessed tensor (C, H, W)
        """
        # Apply normalization
        augmented = self.transform(image=image)
        image = augmented['image']
        
        # Convert to tensor
        image = torch.from_numpy(image).permute(2, 0, 1).float()
        
        return image
    
    @torch.no_grad()
    def predict_tile(self, image: np.ndarray) -> np.ndarray:
        """
        Predict land cover for a single image tile.
        
        Args:
            image: Input image (H, W, C) in RGB format
        
        Returns:
            Predicted mask (H, W) with class indices
        """
        # Preprocess
        image_tensor = self.preprocess_image(image)
        image_tensor = image_tensor.unsqueeze(0).to(self.device)
        
        # Forward pass
        output = self.model(image_tensor)
        
        # Get prediction
        prediction = output.argmax(dim=1).squeeze(0).cpu().numpy()
        
        return prediction
    
    def predict_large_image(
        self,
        image_path: str,
        overlap: int = 32,
        bands: list = None
    ) -> Tuple[np.ndarray, Dict]:
        """
        Predict land cover for large GeoTIFF using sliding window.
        
        Args:
            image_path: Path to GeoTIFF image
            overlap: Overlap between tiles in pixels
            bands: Spectral bands to use (default: RGB)
        
        Returns:
            prediction: Full resolution prediction mask
            metadata: Dictionary with geospatial metadata
        """
        if bands is None:
            bands = [0, 1, 2]  # RGB
        
        with rasterio.open(image_path) as src:
            height, width = src.shape
            transform = src.transform
            crs = src.crs
            
            # Read all bands needed
            image_data = src.read(bands)
            image_data = np.transpose(image_data, (1, 2, 0))  # HWC format
            
            # Normalize to 0-1 range for satellite data
            if image_data.max() > 1.0:
                image_data = image_data.astype(np.float32) / 65535.0
            
            # Handle multi-band data
            if image_data.shape[2] != 3:
                # Use only first 3 bands or pad
                if image_data.shape[2] >= 3:
                    image_data = image_data[:, :, :3]
                else:
                    # Pad with zeros
                    padded = np.zeros((height, width, 3), dtype=np.float32)
                    padded[:, :, :image_data.shape[2]] = image_data
                    image_data = padded
        
        # Create output mask
        prediction = np.zeros((height, width), dtype=np.uint8)
        
        # Sliding window parameters
        tile_size = self.input_size
        step = tile_size - overlap
        
        # Process tiles
        y_tiles = []
        x_tiles = []
        
        for y in range(0, height, step):
            for x in range(0, width, step):
                y_tiles.append(y)
                x_tiles.append(x)
        
        # Predict each tile
        for i, (y, x) in enumerate(tqdm(zip(y_tiles, x_tiles), desc='Predicting tiles')):
            # Extract tile
            y_end = min(y + tile_size, height)
            x_end = min(x + tile_size, width)
            
            tile = image_data[y:y_end, x:x_end]
            
            # Resize if necessary
            if tile.shape[0] != tile_size or tile.shape[1] != tile_size:
                tile = cv2.resize(tile, (tile_size, tile_size))
            
            # Predict
            pred_tile = self.predict_tile(tile)
            
            # Resize back if needed
            if pred_tile.shape[0] != (y_end - y) or pred_tile.shape[1] != (x_end - x):
                pred_tile = cv2.resize(pred_tile, (x_end - x, y_end - y), 
                                       interpolation=cv2.INTER_NEAREST)
            
            # Blend overlapping regions (simple averaging for now)
            if overlap > 0 and i > 0:
                # Simple approach: overwrite (can be improved with weighted blending)
                prediction[y:y_end, x:x_end] = pred_tile
            else:
                prediction[y:y_end, x:x_end] = pred_tile
        
        metadata = {
            'transform': transform,
            'crs': crs,
            'height': height,
            'width': width,
            'source': image_path
        }
        
        return prediction, metadata
    
    def save_prediction(
        self,
        prediction: np.ndarray,
        metadata: Dict,
        output_path: str
    ):
        """
        Save prediction as GeoTIFF.
        
        Args:
            prediction: Prediction mask (H, W)
            metadata: Geospatial metadata
            output_path: Output file path
        """
        with rasterio.open(
            output_path,
            'w',
            driver='GTiff',
            height=prediction.shape[0],
            width=prediction.shape[1],
            count=1,
            dtype=prediction.dtype,
            crs=metadata['crs'],
            transform=metadata['transform']
        ) as dst:
            dst.write(prediction, 1)
        
        print(f"Prediction saved to {output_path}")
    
    def predict_and_save(
        self,
        image_path: str,
        output_path: str,
        overlap: int = 32
    ):
        """
        Complete prediction pipeline: load, predict, save.
        
        Args:
            image_path: Input image path
            output_path: Output prediction path
            overlap: Tile overlap in pixels
        """
        prediction, metadata = self.predict_large_image(image_path, overlap)
        self.save_prediction(prediction, metadata, output_path)
        
        return prediction, metadata


def predict_land_cover(
    image_path: str,
    model_path: str,
    config_path: str,
    output_path: Optional[str] = None,
    device: Optional[str] = None
) -> Tuple[np.ndarray, Dict]:
    """
    Convenience function for land cover prediction.
    
    Args:
        image_path: Path to input satellite image
        model_path: Path to trained model checkpoint
        config_path: Path to configuration YAML file
        output_path: Optional path to save prediction
        device: Device for inference
    
    Returns:
        prediction: Land cover prediction mask
        metadata: Geospatial metadata
    """
    import yaml
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    predictor = LandCoverPredictor(model_path, config, device)
    
    if output_path:
        prediction, metadata = predictor.predict_and_save(image_path, output_path)
    else:
        prediction, metadata = predictor.predict_large_image(image_path)
    
    return prediction, metadata


if __name__ == "__main__":
    import yaml
    
    # Example usage
    config_path = "config.yaml"
    model_path = "models/best_model.pth"
    image_path = "data/test/images/test_image.tif"
    output_path = "data/predictions/test_prediction.tif"
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    predictor = LandCoverPredictor(model_path, config)
    
    if os.path.exists(image_path):
        prediction, metadata = predictor.predict_and_save(image_path, output_path)
        print(f"Prediction shape: {prediction.shape}")
        print(f"Unique classes: {np.unique(prediction)}")
    else:
        print(f"Test image not found: {image_path}")
        print("Please provide a valid satellite image for testing.")
