"""
Heat Risk Algorithm Module
Calculates urban heat vulnerability scores from land cover classifications
"""

import numpy as np
from typing import Dict, Tuple, Optional
import rasterio


def calculate_heat_risk(
    land_cover: np.ndarray,
    weights: Optional[Dict[int, float]] = None,
    normalize: bool = True
) -> np.ndarray:
    """
    Calculate heat risk score from land cover classification.
    
    The algorithm assigns weights to different land cover types based on
    their contribution to urban heat island effects:
    - Impervious surfaces (roofs, roads) absorb and retain heat
    - Vegetation provides cooling through evapotranspiration
    - Water bodies have cooling effects
    
    Args:
        land_cover: Land cover mask with class indices (H, W)
            Expected classes:
                0: roofs/built-up
                1: roads
                2: trees/vegetation
                3: water
                4: bare soil
        weights: Dictionary mapping class indices to heat risk weights
                 (positive = heating, negative = cooling)
        normalize: Whether to normalize output to [0, 1] range
    
    Returns:
        Heat risk score array (H, W)
    """
    # Default weights based on literature
    if weights is None:
        weights = {
            0: 0.35,   # roofs: high heat absorption
            1: 0.30,   # roads: high heat absorption
            2: -0.40,  # trees: strong cooling effect
            3: -0.45,  # water: strong cooling effect
            4: 0.20    # bare soil: moderate heat absorption
        }
    
    height, width = land_cover.shape
    heat_risk = np.zeros((height, width), dtype=np.float32)
    
    # Apply weights for each class
    for class_idx, weight in weights.items():
        mask = land_cover == class_idx
        heat_risk[mask] = weight
    
    # Normalize to [0, 1] if requested
    if normalize:
        min_val = heat_risk.min()
        max_val = heat_risk.max()
        
        if max_val - min_val > 0:
            heat_risk = (heat_risk - min_val) / (max_val - min_val)
        else:
            heat_risk = np.zeros_like(heat_risk)
    
    return heat_risk


def generate_vulnerability_score(
    heat_risk: np.ndarray,
    population_density: Optional[np.ndarray] = None,
    socioeconomic_factor: Optional[np.ndarray] = None,
    alpha: float = 0.6,
    beta: float = 0.2,
    gamma: float = 0.2
) -> np.ndarray:
    """
    Generate comprehensive vulnerability score combining multiple factors.
    
    Vulnerability = α * Heat Risk + β * Population Density + γ * Socioeconomic Factor
    
    Args:
        heat_risk: Normalized heat risk score (H, W)
        population_density: Normalized population density (H, W), optional
        socioeconomic_factor: Normalized socioeconomic vulnerability (H, W), optional
                             (higher = more vulnerable populations)
        alpha: Weight for heat risk component
        beta: Weight for population density component
        gamma: Weight for socioeconomic factor component
    
    Returns:
        Comprehensive vulnerability score (H, W)
    """
    height, width = heat_risk.shape
    vulnerability = alpha * heat_risk.copy()
    
    # Add population density component if available
    if population_density is not None:
        # Normalize if needed
        pop_norm = population_density.astype(np.float32)
        if pop_norm.max() > 1.0:
            pop_norm = (pop_norm - pop_norm.min()) / (pop_norm.max() - pop_norm.min())
        
        vulnerability += beta * pop_norm
    
    # Add socioeconomic factor if available
    if socioeconomic_factor is not None:
        # Ensure normalized
        soc_norm = socioeconomic_factor.astype(np.float32)
        if soc_norm.max() > 1.0:
            soc_norm = (soc_norm - soc_norm.min()) / (soc_norm.max() - soc_norm.min())
        
        vulnerability += gamma * soc_norm
    
    # Clip to valid range
    vulnerability = np.clip(vulnerability, 0, 1)
    
    return vulnerability


def classify_vulnerability_levels(
    vulnerability: np.ndarray,
    thresholds: Optional[Tuple[float, float, float]] = None
) -> np.ndarray:
    """
    Classify vulnerability into discrete levels.
    
    Args:
        vulnerability: Continuous vulnerability score (H, W)
        thresholds: Tuple of (low, medium, high) thresholds
                   Default: (0.3, 0.5, 0.7)
    
    Returns:
        Classification mask with levels:
            0: Very Low
            1: Low
            2: Medium
            3: High
            4: Very High
    """
    if thresholds is None:
        low_thresh = 0.3
        med_thresh = 0.5
        high_thresh = 0.7
    else:
        low_thresh, med_thresh, high_thresh = thresholds
    
    height, width = vulnerability.shape
    classification = np.zeros((height, width), dtype=np.uint8)
    
    # Very Low: < low_thresh
    classification[vulnerability < low_thresh] = 0
    
    # Low: low_thresh to med_thresh
    classification[(vulnerability >= low_thresh) & (vulnerability < med_thresh)] = 1
    
    # Medium: med_thresh to high_thresh
    classification[(vulnerability >= med_thresh) & (vulnerability < high_thresh)] = 2
    
    # High: high_thresh to 0.85
    classification[(vulnerability >= high_thresh) & (vulnerability < 0.85)] = 3
    
    # Very High: >= 0.85
    classification[vulnerability >= 0.85] = 4
    
    return classification


def identify_priority_areas(
    vulnerability: np.ndarray,
    min_area: int = 100,
    threshold: float = 0.7
) -> Dict[str, any]:
    """
    Identify contiguous priority areas for intervention.
    
    Args:
        vulnerability: Vulnerability score array (H, W)
        min_area: Minimum area (in pixels) to consider as a priority zone
        threshold: Vulnerability threshold for high-risk areas
    
    Returns:
        Dictionary with:
            'mask': Binary mask of priority areas
            'num_zones': Number of distinct priority zones
            'total_area': Total area of priority zones (pixels)
            'zones': List of zone statistics
    """
    from scipy import ndimage
    
    # Create binary mask of high-vulnerability areas
    high_vuln_mask = vulnerability >= threshold
    
    # Label connected components
    labeled, num_features = ndimage.label(high_vuln_mask)
    
    # Filter by minimum area
    zone_stats = []
    filtered_mask = np.zeros_like(high_vuln_mask)
    
    for zone_id in range(1, num_features + 1):
        zone_mask = labeled == zone_id
        area = np.sum(zone_mask)
        
        if area >= min_area:
            zone_coords = np.where(zone_mask)
            centroid_y = np.mean(zone_coords[0])
            centroid_x = np.mean(zone_coords[1])
            max_vuln = vulnerability[zone_mask].max()
            mean_vuln = vulnerability[zone_mask].mean()
            
            zone_stats.append({
                'id': zone_id,
                'area': int(area),
                'centroid': (float(centroid_y), float(centroid_x)),
                'max_vulnerability': float(max_vuln),
                'mean_vulnerability': float(mean_vuln)
            })
            
            filtered_mask[zone_mask] = True
    
    total_area = np.sum(filtered_mask)
    
    return {
        'mask': filtered_mask,
        'num_zones': len(zone_stats),
        'total_area': int(total_area),
        'zones': zone_stats
    }


def create_vulnerability_map_from_prediction(
    land_cover_path: str,
    output_path: Optional[str] = None,
    config: Optional[Dict] = None
) -> Tuple[np.ndarray, Dict]:
    """
    Complete pipeline: load land cover prediction and generate vulnerability map.
    
    Args:
        land_cover_path: Path to land cover GeoTIFF
        output_path: Optional path to save vulnerability map
        config: Configuration dictionary with weights and thresholds
    
    Returns:
        vulnerability: Vulnerability score array
        metadata: Processing metadata
    """
    # Load land cover data
    with rasterio.open(land_cover_path) as src:
        land_cover = src.read(1)
        transform = src.transform
        crs = src.crs
        height, width = src.shape
    
    # Get weights from config or use defaults
    if config and 'heat_risk' in config:
        hr_config = config['heat_risk']
        weights = {
            0: hr_config.get('roof_weight', 0.35),
            1: hr_config.get('road_weight', 0.30),
            2: hr_config.get('trees_weight', -0.40),
            3: hr_config.get('water_weight', -0.45),
            4: hr_config.get('bare_soil_weight', 0.20)
        }
    else:
        weights = None
    
    # Calculate heat risk
    heat_risk = calculate_heat_risk(land_cover, weights=weights, normalize=True)
    
    # For now, vulnerability = heat risk (can be extended with population/socioeconomic data)
    vulnerability = heat_risk.copy()
    
    metadata = {
        'transform': transform,
        'crs': crs,
        'height': height,
        'width': width,
        'source': land_cover_path,
        'min_vulnerability': float(vulnerability.min()),
        'max_vulnerability': float(vulnerability.max()),
        'mean_vulnerability': float(vulnerability.mean())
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
            dtype=np.float32,
            crs=crs,
            transform=transform
        ) as dst:
            dst.write(vulnerability, 1)
        print(f"Vulnerability map saved to {output_path}")
    
    return vulnerability, metadata


def compare_dl_vs_ndvi_vulnerability(
    dl_land_cover: np.ndarray,
    ndvi_land_cover: np.ndarray,
    weights: Optional[Dict[int, float]] = None
) -> Dict[str, float]:
    """
    Compare vulnerability maps generated from DL vs NDVI-based land cover.
    
    Args:
        dl_land_cover: Land cover from deep learning model
        ndvi_land_cover: Land cover from NDVI baseline
        weights: Heat risk weights
    
    Returns:
        Dictionary with comparison metrics
    """
    # Calculate heat risk for both methods
    dl_risk = calculate_heat_risk(dl_land_cover, weights=weights, normalize=True)
    ndvi_risk = calculate_heat_risk(ndvi_land_cover, weights=weights, normalize=True)
    
    # Calculate differences
    diff = np.abs(dl_risk - ndvi_risk)
    mean_diff = np.mean(diff)
    max_diff = np.max(diff)
    std_diff = np.std(diff)
    
    # Correlation
    correlation = np.corrcoef(dl_risk.flatten(), ndvi_risk.flatten())[0, 1]
    
    # Agreement on high-risk areas
    dl_high = dl_risk > 0.7
    ndvi_high = ndvi_risk > 0.7
    agreement = np.mean(dl_high == ndvi_high)
    
    return {
        'mean_difference': float(mean_diff),
        'max_difference': float(max_diff),
        'std_difference': float(std_diff),
        'correlation': float(correlation),
        'high_risk_agreement': float(agreement)
    }


if __name__ == "__main__":
    # Example usage with synthetic data
    print("Testing heat risk calculation...")
    
    # Create synthetic land cover map
    synthetic_lc = np.random.randint(0, 5, size=(100, 100))
    
    # Calculate heat risk
    heat_risk = calculate_heat_risk(synthetic_lc, normalize=True)
    print(f"Heat risk range: [{heat_risk.min():.3f}, {heat_risk.max():.3f}]")
    print(f"Heat risk mean: {heat_risk.mean():.3f}")
    
    # Generate vulnerability
    vulnerability = generate_vulnerability_score(heat_risk)
    print(f"Vulnerability range: [{vulnerability.min():.3f}, {vulnerability.max():.3f}]")
    
    # Classify levels
    levels = classify_vulnerability_levels(vulnerability)
    print(f"Vulnerability levels: {np.unique(levels, return_counts=True)}")
    
    print("\nHeat risk module ready for use!")
