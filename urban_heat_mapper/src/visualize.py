"""
Visualization Module - Interactive Vulnerability Maps
Generates interactive HTML maps using Folium for exploring urban heat vulnerabilities
"""

import os
import numpy as np
import rasterio
from typing import Dict, List, Optional, Tuple, Union
import folium
from folium import plugins
import branca.colormap as cm
from PIL import Image


# Land cover color scheme
LAND_COVER_COLORS = {
    0: {'name': 'Roofs/Built-up', 'color': '#FF6B6B'},      # Red
    1: {'name': 'Roads', 'color': '#95A5A6'},                # Gray
    2: {'name': 'Trees/Vegetation', 'color': '#27AE60'},     # Green
    3: {'name': 'Water', 'color': '#3498DB'},                # Blue
    4: {'name': 'Bare Soil', 'color': '#D4AC6E'}             # Tan
}

# Vulnerability level colors
VULNERABILITY_COLORS = {
    0: {'name': 'Very Low', 'color': '#2ECC71'},      # Green
    1: {'name': 'Low', 'color': '#F1C40F'},           # Yellow
    2: {'name': 'Medium', 'color': '#F39C12'},        # Orange
    3: {'name': 'High', 'color': '#E67E22'},          # Dark Orange
    4: {'name': 'Very High', 'color': '#E74C3C'}      # Red
}


def create_land_cover_overlay(
    land_cover: np.ndarray,
    transform: rasterio.Affine,
    opacity: float = 0.7
) -> Tuple[np.ndarray, Dict]:
    """
    Create RGB overlay for land cover map.
    
    Args:
        land_cover: Land cover classification array (H, W)
        transform: Geospatial transform
        opacity: Overlay opacity
    
    Returns:
        rgb_array: RGB image array
        bounds: Geographic bounds [min_lat, min_lon, max_lat, max_lon]
    """
    height, width = land_cover.shape
    
    # Create RGB array
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Assign colors to each class
    for class_idx, info in LAND_COVER_COLORS.items():
        mask = land_cover == class_idx
        color_hex = info['color']
        color_rgb = tuple(int(color_hex[i:i+2], 16) for i in (1, 3, 5))
        
        rgb[mask] = color_rgb
    
    return rgb, {}


def create_vulnerability_overlay(
    vulnerability: np.ndarray,
    transform: rasterio.Affine,
    colormap_type: str = 'YlOrRd',
    opacity: float = 0.7
) -> Tuple[np.ndarray, cm.LinearColormap]:
    """
    Create colored overlay for vulnerability map.
    
    Args:
        vulnerability: Vulnerability score array (H, W) with values in [0, 1]
        transform: Geospatial transform
        colormap_type: Matplotlib colormap name
        opacity: Overlay opacity
    
    Returns:
        rgba_array: RGBA image array
        colormap: Folium colormap object
    """
    from matplotlib import cm as mpl_cm
    
    # Get colormap
    mpl_colormap = getattr(mpl_cm, colormap_type, mpl_cm.YlOrRd)
    
    # Normalize vulnerability to [0, 1]
    vuln_norm = np.clip(vulnerability, 0, 1)
    
    # Apply colormap (returns RGBA in range [0, 1])
    rgba_float = mpl_colormap(vuln_norm)
    
    # Convert to uint8
    rgba = (rgba_float * 255).astype(np.uint8)
    
    # Create folium colormap for legend
    colormap = cm.LinearColormap(
        colors=[mpl_colormap(i) for i in np.linspace(0, 1, 10)],
        vmin=0,
        vmax=1,
        caption='Heat Vulnerability Score'
    )
    
    return rgba, colormap


def get_geographic_bounds(
    transform: rasterio.Affine,
    height: int,
    width: int,
    crs: Optional[any] = None
) -> List[float]:
    """
    Calculate geographic bounds from raster metadata.
    
    Returns:
        bounds: [min_lat, min_lon, max_lat, max_lon]
    """
    # Get corner coordinates
    left, top = transform * (0, 0)
    right, bottom = transform * (width, height)
    
    # If CRS is not lat/lon, we'd need to reproject
    # For simplicity, assume input is already in appropriate projection
    if crs and not crs.is_geographic:
        # Would need pyproj for proper reprojection
        # For now, return as-is with warning
        print("Warning: Non-geographic CRS detected. Bounds may be inaccurate.")
    
    # Return as [min_lat, min_lon, max_lat, max_lon]
    # Note: In projected coords, this might be [min_y, min_x, max_y, max_x]
    min_lat = min(top, bottom)
    max_lat = max(top, bottom)
    min_lon = min(left, right)
    max_lon = max(left, right)
    
    return [min_lat, min_lon, max_lat, max_lon]


def create_interactive_map(
    land_cover_path: str,
    vulnerability_path: Optional[str] = None,
    output_path: str = "data/maps/vulnerability_map.html",
    center: Optional[Tuple[float, float]] = None,
    zoom_start: int = 13,
    show_land_cover: bool = True,
    show_vulnerability: bool = True,
    show_priority_areas: bool = False
) -> folium.Map:
    """
    Create an interactive Folium map with land cover and vulnerability overlays.
    
    Args:
        land_cover_path: Path to land cover GeoTIFF
        vulnerability_path: Path to vulnerability GeoTIFF (optional)
        output_path: Output HTML file path
        center: Map center coordinates (lat, lon). If None, calculated from data
        zoom_start: Initial zoom level
        show_land_cover: Whether to show land cover layer
        show_vulnerability: Whether to show vulnerability layer
        show_priority_areas: Whether to highlight priority intervention areas
    
    Returns:
        folium.Map object
    """
    # Load land cover data
    with rasterio.open(land_cover_path) as src:
        land_cover = src.read(1)
        transform = src.transform
        crs = src.crs
        height, width = src.shape
        bounds = get_geographic_bounds(transform, height, width, crs)
    
    # Calculate center if not provided
    if center is None:
        center = ((bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2)
    
    # Create base map
    m = folium.Map(
        location=center,
        zoom_start=zoom_start,
        tiles='OpenStreetMap'
    )
    
    # Add land cover layer
    if show_land_cover:
        rgb_overlay, _ = create_land_cover_overlay(land_cover, transform)
        
        # Convert to PIL Image for folium
        img = Image.fromarray(rgb_overlay)
        
        # Create ImageOverlay
        land_cover_layer = folium.raster_layers.ImageOverlay(
            image=img,
            bounds=[[bounds[0], bounds[1]], [bounds[2], bounds[3]]],
            name='Land Cover',
            opacity=0.7,
            interactive=True,
            cross_origin=False,
            zindex=1
        )
        land_cover_layer.add_to(m)
        
        # Add legend for land cover
        legend_html = '''
        <div style="position: fixed; bottom: 50px; left: 50px; width: 200px; 
                    background-color: white; border:2px solid grey; z-index:9999; 
                    font-size:14px; padding: 10px">
        <b>Land Cover Classes</b><br>
        '''
        for class_idx, info in LAND_COVER_COLORS.items():
            legend_html += f'''
            <i style="background:{info['color']}; width:12px; height:12px; 
                      display:inline-block"></i> {info['name']}<br>
            '''
        legend_html += '</div>'
        m.get_root().html.add_child(folium.Element(legend_html))
    
    # Add vulnerability layer
    if show_vulnerability and vulnerability_path and os.path.exists(vulnerability_path):
        with rasterio.open(vulnerability_path) as src:
            vulnerability = src.read(1)
        
        # Create vulnerability overlay
        from matplotlib import cm as mpl_cm
        mpl_colormap = mpl_cm.YlOrRd
        
        vuln_norm = np.clip(vulnerability, 0, 1)
        rgba_float = mpl_colormap(vuln_norm)
        rgba = (rgba_float * 255).astype(np.uint8)
        
        # Set alpha based on vulnerability (more vulnerable = more opaque)
        rgba[:, :, 3] = (vuln_norm * 200 + 55).astype(np.uint8)
        
        img = Image.fromarray(rgba)
        
        vuln_layer = folium.raster_layers.ImageOverlay(
            image=img,
            bounds=[[bounds[0], bounds[1]], [bounds[2], bounds[3]]],
            name='Heat Vulnerability',
            opacity=0.8,
            interactive=True,
            cross_origin=False,
            zindex=2
        )
        vuln_layer.add_to(m)
        
        # Add vulnerability legend
        vuln_legend_html = '''
        <div style="position: fixed; bottom: 50px; right: 50px; width: 200px; 
                    background-color: white; border:2px solid grey; z-index:9999; 
                    font-size:14px; padding: 10px">
        <b>Heat Vulnerability</b><br>
        <i style="background:#ffffcc; width:12px; height:12px; display:inline-block"></i> Low<br>
        <i style="background:#fd8d3c; width:12px; height:12px; display:inline-block"></i> Medium<br>
        <i style="background:#e31a1c; width:12px; height:12px; display:inline-block"></i> High<br>
        </div>
        '''
        m.get_root().html.add_child(folium.Element(vuln_legend_html))
    
    # Add layer control
    folium.LayerControl().add_to(m)
    
    # Add fullscreen button
    plugins.Fullscreen().add_to(m)
    
    # Add minimap
    plugins.MiniMap(toggle_display='auto').add_to(m)
    
    # Save map
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    m.save(output_path)
    print(f"Interactive map saved to {output_path}")
    
    return m


def create_comparison_map(
    dl_land_cover_path: str,
    ndvi_land_cover_path: str,
    output_path: str = "data/maps/comparison_map.html",
    center: Optional[Tuple[float, float]] = None,
    zoom_start: int = 13
) -> folium.Map:
    """
    Create side-by-side comparison map of DL vs NDVI predictions.
    
    Args:
        dl_land_cover_path: Path to DL-based land cover
        ndvi_land_cover_path: Path to NDVI-based land cover
        output_path: Output HTML file path
        center: Map center coordinates
        zoom_start: Initial zoom level
    
    Returns:
        folium.Map object with side-by-side comparison
    """
    # Load both datasets
    with rasterio.open(dl_land_cover_path) as src:
        dl_land_cover = src.read(1)
        dl_transform = src.transform
        dl_bounds = get_geographic_bounds(dl_transform, src.height, src.width, src.crs)
    
    with rasterio.open(ndvi_land_cover_path) as src:
        ndvi_land_cover = src.read(1)
        ndvi_transform = src.transform
        ndvi_bounds = get_geographic_bounds(ndvi_transform, src.height, src.width, src.crs)
    
    if center is None:
        center = ((dl_bounds[0] + dl_bounds[2]) / 2, (dl_bounds[1] + dl_bounds[3]) / 2)
    
    # Create base map
    m = folium.Map(location=center, zoom_start=zoom_start)
    
    # Create RGB overlays
    dl_rgb, _ = create_land_cover_overlay(dl_land_cover, dl_transform)
    ndvi_rgb, _ = create_land_cover_overlay(ndvi_land_cover, ndvi_transform)
    
    # Add DL prediction (left side)
    dl_img = Image.fromarray(dl_rgb)
    folium.raster_layers.ImageOverlay(
        image=dl_img,
        bounds=[[dl_bounds[0], dl_bounds[1]], [dl_bounds[2], dl_bounds[3]]],
        name='Deep Learning Prediction',
        opacity=0.8
    ).add_to(m)
    
    # Add NDVI prediction (right side, slightly offset for visualization)
    ndvi_img = Image.fromarray(ndvi_rgb)
    folium.raster_layers.ImageOverlay(
        image=ndvi_img,
        bounds=[[ndvi_bounds[0], ndvi_bounds[1]], [ndvi_bounds[2], ndvi_bounds[3]]],
        name='NDVI Baseline Prediction',
        opacity=0.8
    ).add_to(m)
    
    # Add legend
    comparison_legend = '''
    <div style="position: fixed; top: 50px; left: 50px; width: 250px; 
                background-color: white; border:2px solid grey; z-index:9999; 
                font-size:14px; padding: 10px">
    <b>Method Comparison</b><br>
    <i style="background:#FF6B6B; width:12px; height:12px; display:inline-block"></i> Roofs<br>
    <i style="background:#95A5A6; width:12px; height:12px; display:inline-block"></i> Roads<br>
    <i style="background:#27AE60; width:12px; height:12px; display:inline-block"></i> Vegetation<br>
    <i style="background:#3498DB; width:12px; height:12px; display:inline-block"></i> Water<br>
    <i style="background:#D4AC6E; width:12px; height:12px; display:inline-block"></i> Bare Soil<br>
    <hr>
    Toggle layers to compare methods
    </div>
    '''
    m.get_root().html.add_child(folium.Element(comparison_legend))
    
    folium.LayerControl().add_to(m)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    m.save(output_path)
    print(f"Comparison map saved to {output_path}")
    
    return m


def export_vulnerability_report(
    vulnerability: np.ndarray,
    land_cover: np.ndarray,
    output_path: str = "data/maps/vulnerability_report.txt"
):
    """
    Export a text report summarizing vulnerability statistics.
    
    Args:
        vulnerability: Vulnerability score array
        land_cover: Land cover classification array
        output_path: Output text file path
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("URBAN HEAT VULNERABILITY REPORT\n")
        f.write("=" * 60 + "\n\n")
        
        # Overall statistics
        f.write("OVERALL STATISTICS\n")
        f.write("-" * 40 + "\n")
        f.write(f"Total Area Analyzed: {vulnerability.size} pixels\n")
        f.write(f"Mean Vulnerability: {vulnerability.mean():.3f}\n")
        f.write(f"Std Vulnerability: {vulnerability.std():.3f}\n")
        f.write(f"Min Vulnerability: {vulnerability.min():.3f}\n")
        f.write(f"Max Vulnerability: {vulnerability.max():.3f}\n\n")
        
        # Vulnerability distribution
        f.write("VULNERABILITY DISTRIBUTION\n")
        f.write("-" * 40 + "\n")
        levels = ['Very Low', 'Low', 'Medium', 'High', 'Very High']
        thresholds = [0.3, 0.5, 0.7, 0.85]
        
        counts = []
        prev_thresh = 0
        for i, thresh in enumerate(thresholds):
            if i < len(thresholds) - 1:
                count = np.sum((vulnerability >= prev_thresh) & (vulnerability < thresh))
            else:
                count = np.sum(vulnerability >= prev_thresh)
            counts.append(count)
            prev_thresh = thresh
        
        # Very High category
        counts.append(np.sum(vulnerability >= 0.85))
        
        total = vulnerability.size
        for level, count in zip(levels, counts):
            pct = (count / total) * 100
            f.write(f"{level:12}: {count:8} pixels ({pct:5.1f}%)\n")
        
        f.write("\n")
        
        # Land cover distribution
        f.write("LAND COVER DISTRIBUTION\n")
        f.write("-" * 40 + "\n")
        for class_idx, info in LAND_COVER_COLORS.items():
            count = np.sum(land_cover == class_idx)
            pct = (count / total) * 100
            f.write(f"{info['name']:20}: {count:8} pixels ({pct:5.1f}%)\n")
        
        f.write("\n")
        
        # Priority areas
        high_vuln_area = np.sum(vulnerability > 0.7)
        high_vuln_pct = (high_vuln_area / total) * 100
        f.write("PRIORITY INTERVENTION AREAS\n")
        f.write("-" * 40 + "\n")
        f.write(f"High Vulnerability Area (>0.7): {high_vuln_area} pixels ({high_vuln_pct:.1f}%)\n")
        
        f.write("\n" + "=" * 60 + "\n")
        f.write("Report generated successfully.\n")
    
    print(f"Vulnerability report saved to {output_path}")


if __name__ == "__main__":
    print("Visualization module loaded successfully!")
    print("\nAvailable functions:")
    print("  - create_interactive_map(): Generate interactive HTML vulnerability map")
    print("  - create_comparison_map(): Compare DL vs NDVI predictions")
    print("  - export_vulnerability_report(): Generate summary statistics report")
