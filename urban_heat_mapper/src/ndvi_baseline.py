"""
NDVI Baseline Module
Implements traditional spectral index-based land cover classification
for comparison with deep learning approaches
"""

import numpy as np
import rasterio
from typing import Tuple, Dict, Optional
import cv2


def calculate_ndvi(
    image: np.ndarray,
    nir_band: int = 3,
    red_band: int = 0,
    nodata_value: Optional[float] = None
) -> np.ndarray:
    """
    Calculate Normalized Difference Vegetation Index (NDVI).
    
    NDVI = (NIR - Red) / (NIR + Red)
    
    Args:
        image: Multi-band image array (H, W, C) or (C, H, W)
        nir_band: Index of Near-Infrared band (default: 3 for 4-band imagery)
        red_band: Index of Red band (default: 0)
        nodata_value: Value to treat as no-data (optional)
    
    Returns:
        NDVI array with values in range [-1, 1]
    """
    # Ensure correct shape (H, W, C)
    if image.ndim == 3 and image.shape[0] < image.shape[2]:
        # Likely (C, H, W), transpose to (H, W, C)
        image = np.transpose(image, (1, 2, 0))
    
    # Extract bands as float to avoid overflow
    nir = image[:, :, nir_band].astype(np.float32)
    red = image[:, :, red_band].astype(np.float32)
    
    # Calculate NDVI
    denominator = nir + red
    ndvi = np.where(
        denominator == 0,
        0,  # Avoid division by zero
        (nir - red) / denominator
    )
    
    # Handle nodata values
    if nodata_value is not None:
        mask = (image[:, :, nir_band] == nodata_value) | \
               (image[:, :, red_band] == nodata_value)
        ndvi[mask] = np.nan
    
    return ndvi


def calculate_ndbi(
    image: np.ndarray,
    swir_band: int = 5,
    nir_band: int = 3
) -> np.ndarray:
    """
    Calculate Normalized Difference Built-up Index (NDBI).
    
    NDBI = (SWIR - NIR) / (SWIR + NIR)
    
    Useful for identifying built-up areas (roads, roofs).
    
    Args:
        image: Multi-band image array (H, W, C)
        swir_band: Index of Short-Wave Infrared band
        nir_band: Index of Near-Infrared band
    
    Returns:
        NDBI array with values in range [-1, 1]
    """
    if image.ndim == 3 and image.shape[0] < image.shape[2]:
        image = np.transpose(image, (1, 2, 0))
    
    swir = image[:, :, swir_band].astype(np.float32)
    nir = image[:, :, nir_band].astype(np.float32)
    
    denominator = swir + nir
    ndbi = np.where(
        denominator == 0,
        0,
        (swir - nir) / denominator
    )
    
    return ndbi


def calculate_mndwi(
    image: np.ndarray,
    green_band: int = 1,
    swir_band: int = 5
) -> np.ndarray:
    """
    Calculate Modified Normalized Difference Water Index (MNDWI).
    
    MNDWI = (Green - SWIR) / (Green + SWIR)
    
    Useful for identifying water bodies.
    
    Args:
        image: Multi-band image array (H, W, C)
        green_band: Index of Green band
        swir_band: Index of Short-Wave Infrared band
    
    Returns:
        MNDWI array with values in range [-1, 1]
    """
    if image.ndim == 3 and image.shape[0] < image.shape[2]:
        image = np.transpose(image, (1, 2, 0))
    
    green = image[:, :, green_band].astype(np.float32)
    swir = image[:, :, swir_band].astype(np.float32)
    
    denominator = green + swir
    mndwi = np.where(
        denominator == 0,
        0,
        (green - swir) / denominator
    )
    
    return mndwi


def ndvi_segmentation(
    ndvi: np.ndarray,
    ndbi: Optional[np.ndarray] = None,
    mndwi: Optional[np.ndarray] = None,
    num_classes: int = 5
) -> np.ndarray:
    """
    Segment land cover using spectral indices.
    
    This implements a rule-based classification using thresholds on NDVI,
    NDBI, and MNDWI to classify pixels into land cover categories.
    
    Args:
        ndvi: NDVI array (H, W)
        ndbi: NDBI array (H, W), optional
        mndwi: MNDWI array (H, W), optional
        num_classes: Number of output classes
    
    Returns:
        Segmentation mask with class indices:
            0: roofs/built-up
            1: roads/bare soil
            2: trees/vegetation
            3: water
            4: bare soil
    """
    height, width = ndvi.shape
    mask = np.zeros((height, width), dtype=np.uint8)
    
    # Water detection (high MNDWI or very low NDVI)
    if mndwi is not None:
        water_mask = mndwi > 0.1
        mask[water_mask] = 3  # water
    else:
        # Fallback: use very low NDVI as water proxy
        water_mask = ndvi < -0.3
        mask[water_mask] = 3
    
    # Vegetation detection (high NDVI)
    veg_mask = ndvi > 0.4
    mask[veg_mask] = 2  # trees/vegetation
    
    # Built-up detection (high NDBI, low NDVI)
    if ndbi is not None:
        built_up_mask = (ndbi > 0.0) & (ndvi < 0.2) & ~water_mask
        mask[built_up_mask] = 0  # roofs/built-up
        
        # Roads and bare soil (moderate NDBI, low NDVI)
        road_bare_mask = (ndbi > -0.1) & (ndbi <= 0.0) & (ndvi < 0.2) & ~water_mask
        mask[road_bare_mask] = 1  # roads
    
    # Remaining areas: assign based on NDVI ranges
    unclassified = (mask == 0) & ~water_mask & ~veg_mask
    
    if ndbi is not None:
        # Low NDVI, negative NDBI: likely roads
        road_mask = unclassified & (ndvi < 0.1) & (ndbi < 0.0)
        mask[road_mask] = 1
        
        # Moderate NDVI: sparse vegetation or bare soil
        bare_soil_mask = unclassified & (ndvi >= 0.1) & (ndvi < 0.4)
        mask[bare_soil_mask] = 4
    else:
        # Without NDBI, use NDVI thresholds only
        road_mask = unclassified & (ndvi < 0.1)
        mask[road_mask] = 1
        
        bare_soil_mask = unclassified & (ndvi >= 0.1) & (ndvi < 0.4)
        mask[bare_soil_mask] = 4
    
    return mask


def classify_from_rgb(
    image: np.ndarray,
    num_classes: int = 5
) -> np.ndarray:
    """
    Simple rule-based classification from RGB imagery only.
    
    Uses color thresholds when multispectral data is not available.
    Less accurate than NDVI-based methods but useful for RGB-only data.
    
    Args:
        image: RGB image array (H, W, 3) in range [0, 1] or [0, 255]
        num_classes: Number of output classes
    
    Returns:
        Segmentation mask with class indices
    """
    # Normalize to [0, 1] if needed
    if image.max() > 1.0:
        image = image.astype(np.float32) / 255.0
    
    height, width = image.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    
    r = image[:, :, 0]
    g = image[:, :, 1]
    b = image[:, :, 2]
    
    # Simple color-based rules
    
    # Water: dark blue/cyan
    water_mask = (b > r) & (g > r * 0.8) & (r < 0.3)
    mask[water_mask] = 3
    
    # Vegetation: green dominant
    veg_mask = (g > r) & (g > b) & (g > 0.3)
    mask[veg_mask] = 2
    
    # Roofs: gray/red tones, high intensity
    roof_mask = (r > 0.4) & (g > 0.3) & (b > 0.3) & (r > g) & ~water_mask
    mask[roof_mask] = 0
    
    # Roads: gray tones
    road_mask = (np.abs(r - g) < 0.1) & (np.abs(g - b) < 0.1) & (r > 0.2) & (r < 0.6)
    mask[road_mask] = 1
    
    # Bare soil: brown/tan colors
    remaining = mask == 0
    bare_soil_mask = remaining & (r > g) & (g > b)
    mask[bare_soil_mask] = 4
    
    return mask


def compare_with_ground_truth(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    num_classes: int = 5
) -> Dict[str, float]:
    """
    Compare NDVI-based segmentation with ground truth.
    
    Args:
        prediction: Predicted segmentation mask
        ground_truth: Ground truth mask
        num_classes: Number of classes
    
    Returns:
        Dictionary with evaluation metrics
    """
    pred_flat = prediction.flatten()
    gt_flat = ground_truth.flatten()
    
    # Overall accuracy
    accuracy = np.mean(pred_flat == gt_flat)
    
    # Per-class IoU
    ious = []
    for cls in range(num_classes):
        pred_cls = pred_flat == cls
        gt_cls = gt_flat == cls
        
        intersection = np.sum(pred_cls & gt_cls)
        union = np.sum(pred_cls | gt_cls)
        
        if union == 0:
            iou = float('nan')
        else:
            iou = intersection / union
        ious.append(iou)
    
    mean_iou = np.nanmean(ious)
    
    return {
        'accuracy': accuracy,
        'mean_iou': mean_iou,
        'per_class_iou': ious
    }


def process_satellite_image(
    image_path: str,
    output_path: Optional[str] = None,
    use_all_indices: bool = True
) -> Tuple[np.ndarray, Dict]:
    """
    Process satellite image and generate NDVI-based land cover map.
    
    Args:
        image_path: Path to multi-band satellite image (GeoTIFF)
        output_path: Optional path to save output mask
        use_all_indices: Whether to use NDBI and MNDWI in addition to NDVI
    
    Returns:
        segmentation: Land cover segmentation mask
        metadata: Dictionary with processing information
    """
    with rasterio.open(image_path) as src:
        # Read all bands
        image_data = src.read()
        transform = src.transform
        crs = src.crs
        height, width = src.shape
        
        # Transpose to (H, W, C)
        image_data = np.transpose(image_data, (1, 2, 0))
        
        # Normalize if needed
        if image_data.max() > 1.0:
            image_data = image_data.astype(np.float32) / 65535.0
    
    # Calculate indices
    ndvi = calculate_ndvi(image_data, nir_band=3, red_band=0)
    
    if use_all_indices and image_data.shape[2] >= 6:
        ndbi = calculate_ndbi(image_data, swir_band=5, nir_band=3)
        mndwi = calculate_mndwi(image_data, green_band=1, swir_band=5)
    else:
        ndbi = None
        mndwi = None
    
    # Generate segmentation
    segmentation = ndvi_segmentation(ndvi, ndbi, mndwi, num_classes=5)
    
    metadata = {
        'transform': transform,
        'crs': crs,
        'height': height,
        'width': width,
        'source': image_path,
        'indices_used': {
            'ndvi': True,
            'ndbi': ndbi is not None,
            'mndwi': mndwi is not None
        }
    }
    
    # Save if output path provided
    if output_path:
        with rasterio.open(
            output_path,
            'w',
            driver='GTiff',
            height=height,
            width=width,
            count=1,
            dtype=segmentation.dtype,
            crs=crs,
            transform=transform
        ) as dst:
            dst.write(segmentation, 1)
        print(f"NDVI-based segmentation saved to {output_path}")
    
    return segmentation, metadata


if __name__ == "__main__":
    # Example usage with synthetic data
    print("Testing NDVI calculation...")
    
    # Create synthetic 4-band image (RGB + NIR)
    synthetic_image = np.random.rand(100, 100, 4).astype(np.float32)
    
    # Calculate NDVI
    ndvi = calculate_ndvi(synthetic_image, nir_band=3, red_band=0)
    print(f"NDVI range: [{ndvi.min():.3f}, {ndvi.max():.3f}]")
    print(f"NDVI mean: {ndvi.mean():.3f}")
    
    # Generate segmentation
    segmentation = ndvi_segmentation(ndvi, num_classes=5)
    print(f"Segmentation classes: {np.unique(segmentation)}")
    
    print("\nNDVI baseline module ready for use!")
