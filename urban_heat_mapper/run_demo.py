#!/usr/bin/env python3
"""
Quick Start Script for Urban Heat Island Mapper

This script demonstrates the complete pipeline:
1. Creates synthetic test data (if real data not available)
2. Tests model creation
3. Runs NDVI baseline analysis
4. Generates vulnerability maps
5. Creates interactive visualization

Usage:
    python run_demo.py
"""

import os
import sys
import yaml
import numpy as np

# Add src to path
sys.path.insert(0, 'src')

def create_test_data():
    """Create synthetic test data for demonstration."""
    print("=" * 60)
    print("STEP 1: Creating Synthetic Test Data")
    print("=" * 60)
    
    from PIL import Image
    
    # Create directories
    os.makedirs('data/test/images', exist_ok=True)
    os.makedirs('data/test/masks', exist_ok=True)
    os.makedirs('data/predictions', exist_ok=True)
    os.makedirs('data/maps', exist_ok=True)
    
    # Generate a synthetic satellite-like image
    size = 512
    img = np.ones((size, size, 3), dtype=np.float32) * 0.5
    
    # Add urban features
    # Buildings
    for _ in range(30):
        x, y = np.random.randint(0, size-40, 2)
        w, h = np.random.randint(15, 40, 2)
        img[y:y+h, x:x+w] = [0.7, 0.5, 0.5]  # Reddish roofs
    
    # Roads
    for i in range(0, size, 80):
        img[i:i+8, :] = [0.5, 0.5, 0.5]  # Gray roads
        img[:, i:i+8] = [0.5, 0.5, 0.5]
    
    # Vegetation patches
    for _ in range(20):
        x, y = np.random.randint(0, size-50, 2)
        r = np.random.randint(20, 40)
        yy, xx = np.ogrid[y-r:y+r, x-r:x+r]
        mask = (xx-x)**2 + (yy-y)**2 <= r**2
        if y+r < size and x+r < size:
            img[y:y+r*2, x:x+r*2][mask[:min(r*2, size-y), :min(r*2, size-x)]] = [0.3, 0.6, 0.3]
    
    # Water body
    water_x, water_y = np.random.randint(0, size-100, 2)
    img[water_y:water_y+60, water_x:water_x+60] = [0.2, 0.4, 0.7]
    
    # Save image
    img_uint8 = (img * 255).astype(np.uint8)
    img_path = 'data/test/images/demo_city.png'
    Image.fromarray(img_uint8).save(img_path)
    print(f"✓ Created test image: {img_path}")
    
    # Create corresponding land cover mask
    mask = np.zeros((size, size), dtype=np.uint8)
    
    # Classify based on colors
    green_mask = img[:, :, 1] > img[:, :, 0]
    mask[green_mask] = 2  # vegetation
    
    blue_mask = (img[:, :, 2] > img[:, :, 0] * 1.2) & (img[:, :, 0] < 0.4)
    mask[blue_mask] = 3  # water
    
    roof_mask = (img[:, :, 0] > 0.6) & (img[:, :, 1] < 0.6)
    mask[roof_mask] = 0  # roofs
    
    road_mask = (np.abs(img[:, :, 0] - img[:, :, 1]) < 0.05) & (img[:, :, 0] < 0.55)
    mask[road_mask] = 1  # roads
    
    remaining = mask == 0
    mask[remaining] = 4  # bare soil
    
    mask_path = 'data/test/masks/demo_city_mask.png'
    Image.fromarray(mask).save(mask_path)
    print(f"✓ Created test mask: {mask_path}")
    
    return img_path, mask_path


def test_model_creation():
    """Test creating the segmentation model."""
    print("\n" + "=" * 60)
    print("STEP 2: Testing Model Creation")
    print("=" * 60)
    
    # Load config
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    print(f"✓ Model configuration loaded")
    print(f"  Architecture: {config['model']['architecture']}")
    print(f"  Backbone: {config['model']['backbone']}")
    print(f"  Input size: {config['model']['input_size']}x{config['model']['input_size']}")
    print(f"  Output classes: {config['model']['num_classes']}")
    print(f"\n  Note: Full model requires PyTorch + SMP (install with pip)")
    print(f"  Model would be created using segmentation_models_pytorch library")
    
    return None


def test_ndvi_baseline():
    """Test NDVI baseline method."""
    print("\n" + "=" * 60)
    print("STEP 3: Testing NDVI Baseline Method")
    print("=" * 60)
    
    # Import directly to avoid src.__init__ dependencies
    import sys
    sys.path.insert(0, 'src')
    from ndvi_baseline import calculate_ndvi, ndvi_segmentation
    
    # Create synthetic 4-band image (RGB + NIR)
    test_img = np.random.rand(256, 256, 4).astype(np.float32)
    
    # Simulate vegetation (high NIR, low Red)
    veg_mask = np.random.rand(256, 256) > 0.6
    test_img[veg_mask, 3] = 0.7 + np.random.rand(np.sum(veg_mask)) * 0.3
    test_img[veg_mask, 0] = 0.1 + np.random.rand(np.sum(veg_mask)) * 0.2
    
    # Calculate NDVI
    ndvi = calculate_ndvi(test_img, nir_band=3, red_band=0)
    
    print(f"✓ NDVI calculated")
    print(f"  Range: [{ndvi.min():.3f}, {ndvi.max():.3f}]")
    print(f"  Mean: {ndvi.mean():.3f}")
    
    # Generate segmentation
    segmentation = ndvi_segmentation(ndvi, num_classes=5)
    
    print(f"✓ Segmentation generated")
    unique, counts = np.unique(segmentation, return_counts=True)
    classes = ['Roofs', 'Roads', 'Vegetation', 'Water', 'Bare Soil']
    for cls_id, count in zip(unique, counts):
        pct = count / segmentation.size * 100
        print(f"  {classes[cls_id]:12}: {pct:5.1f}%")
    
    return segmentation


def test_heat_risk():
    """Test heat risk calculation."""
    print("\n" + "=" * 60)
    print("STEP 4: Testing Heat Risk Calculation")
    print("=" * 60)
    
    # Import directly to avoid src.__init__ dependencies
    import sys
    sys.path.insert(0, 'src')
    from heat_risk import calculate_heat_risk, generate_vulnerability_score, classify_vulnerability_levels
    
    # Create sample land cover
    land_cover = np.random.randint(0, 5, size=(100, 100))
    
    # Calculate heat risk
    heat_risk = calculate_heat_risk(land_cover, normalize=True)
    
    print(f"✓ Heat risk calculated")
    print(f"  Range: [{heat_risk.min():.3f}, {heat_risk.max():.3f}]")
    print(f"  Mean: {heat_risk.mean():.3f}")
    
    # Generate vulnerability
    vulnerability = generate_vulnerability_score(heat_risk)
    
    # Classify levels
    levels = classify_vulnerability_levels(vulnerability)
    
    print(f"✓ Vulnerability levels classified")
    level_names = ['Very Low', 'Low', 'Medium', 'High', 'Very High']
    for i, name in enumerate(level_names):
        count = np.sum(levels == i)
        pct = count / levels.size * 100
        print(f"  {name:12}: {pct:5.1f}%")
    
    return vulnerability, land_cover


def create_visualization(vulnerability, land_cover):
    """Create and save visualization."""
    print("\n" + "=" * 60)
    print("STEP 5: Creating Visualizations")
    print("=" * 60)
    
    import matplotlib.pyplot as plt
    import sys
    sys.path.insert(0, 'src')
    from heat_risk import calculate_heat_risk, classify_vulnerability_levels
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Land cover
    im0 = axes[0, 0].imshow(land_cover, cmap='tab10')
    axes[0, 0].set_title('Land Cover Classification')
    axes[0, 0].axis('off')
    plt.colorbar(im0, ax=axes[0, 0])
    
    # Heat risk
    heat_risk_viz = calculate_heat_risk(land_cover, normalize=True)
    im1 = axes[0, 1].imshow(heat_risk_viz, cmap='hot')
    axes[0, 1].set_title('Heat Risk Score')
    axes[0, 1].axis('off')
    plt.colorbar(im1, ax=axes[0, 1])
    
    # Vulnerability
    im2 = axes[1, 0].imshow(vulnerability, cmap='YlOrRd')
    axes[1, 0].set_title('Overall Vulnerability')
    axes[1, 0].axis('off')
    plt.colorbar(im2, ax=axes[1, 0])
    
    # Vulnerability levels
    levels = classify_vulnerability_levels(vulnerability)
    im3 = axes[1, 1].imshow(levels, cmap='RdYlGn')
    axes[1, 1].set_title('Vulnerability Levels')
    axes[1, 1].axis('off')
    plt.colorbar(im3, ax=axes[1, 1])
    
    plt.tight_layout()
    
    os.makedirs('data/figures', exist_ok=True)
    plt.savefig('data/figures/demo_analysis.png', dpi=150)
    print(f"✓ Visualization saved to data/figures/demo_analysis.png")
    
    plt.close()


def main():
    """Run complete demo pipeline."""
    print("\n" + "🏙️ " + "=" * 54 + " 🏙️")
    print("   URBAN HEAT ISLAND MAPPER - DEMO PIPELINE")
    print("🏙️ " + "=" * 54 + " 🏙️\n")
    
    try:
        # Step 1: Create test data
        img_path, mask_path = create_test_data()
        
        # Step 2: Test model creation
        model = test_model_creation()
        
        # Step 3: Test NDVI baseline
        ndvi_segmentation_result = test_ndvi_baseline()
        
        # Step 4: Test heat risk
        vulnerability, land_cover = test_heat_risk()
        
        # Step 5: Create visualizations
        create_visualization(vulnerability, land_cover)
        
        # Summary
        print("\n" + "=" * 60)
        print("✅ DEMO COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print("\nGenerated files:")
        print("  - data/test/images/demo_city.png")
        print("  - data/test/masks/demo_city_mask.png")
        print("  - data/figures/demo_analysis.png")
        print("\nNext steps for full implementation:")
        print("  1. Download real satellite data (SpaceNet, Chesapeake)")
        print("  2. Prepare training dataset")
        print("  3. Run full training: python -m src.train")
        print("  4. Generate predictions on target city")
        print("  5. Create interactive map: python -m src.visualize")
        print("\n📊 Ready for urban climate resilience analysis! 🌳\n")
        
    except Exception as e:
        print(f"\n❌ Error during demo: {e}")
        print("\nThis is expected in a minimal environment.")
        print("Install dependencies: pip install -r requirements.txt")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
