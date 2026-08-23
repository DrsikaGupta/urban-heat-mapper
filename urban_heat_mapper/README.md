# Urban Heat Island Mapper

## Project Overview
This project uses deep learning semantic segmentation to identify Urban Heat Islands (UHIs) from satellite imagery. It compares deep learning approaches (SegFormer/U-Net) against traditional spectral indices (NDVI) for mapping urban heat vulnerabilities.

## Research Question
How does a deep learning-based semantic segmentation approach compare to traditional spectral indices (like NDVI) in accurately identifying micro-level urban heat vulnerabilities in high-resolution satellite imagery?

## Tech Stack
- **Python** - Core programming language
- **PyTorch** - Deep learning framework
- **Segmentation Models PyTorch (SMP)** - Pre-trained segmentation models
- **Rasterio/GDAL** - Handling satellite GeoTIFFs
- **Folium/Leaflet.js** - Interactive vulnerability map UI

## Project Structure
```
urban_heat_mapper/
├── data/                    # Satellite imagery datasets
├── models/                  # Trained model checkpoints
├── notebooks/               # Jupyter notebooks for analysis
├── src/                     # Source code
│   ├── __init__.py
│   ├── dataset.py          # Custom dataset loader
│   ├── model.py            # Segmentation model definitions
│   ├── train.py            # Training pipeline
│   ├── inference.py        # Model inference
│   ├── ndvi_baseline.py    # NDVI baseline comparison
│   ├── heat_risk.py        # Heat risk algorithm
│   └── visualize.py        # Map visualization with Folium
├── requirements.txt         # Python dependencies
├── README.md               # This file
└── config.yaml             # Configuration parameters
```

## Key Features
1. **Semantic Segmentation**: Classify land cover (roofs, roads, trees, water, bare soil)
2. **NDVI Baseline**: Traditional spectral index comparison
3. **Heat Risk Algorithm**: Generate vulnerability scores
4. **Interactive Maps**: Color-coded city vulnerability maps

## Getting Started

### Installation
```bash
pip install -r requirements.txt
```

### Usage
1. Download satellite imagery (SpaceNet or Chesapeake Land Cover datasets)
2. Run training: `python src/train.py`
3. Generate predictions: `python src/inference.py`
4. Create vulnerability map: `python src/visualize.py`

## Datasets
- **SpaceNet**: High-resolution satellite imagery with building footprints
- **Chesapeake Land Cover**: Detailed land cover classification data
- Both are freely available for research use

## Expected Output
- Trained segmentation model (.pth)
- Land cover classification maps
- NDVI comparison analysis
- Interactive HTML vulnerability map
