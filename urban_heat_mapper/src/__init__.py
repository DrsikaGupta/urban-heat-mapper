"""
Urban Heat Island Mapper - Source Package
"""

__version__ = "1.0.0"
__author__ = "Urban Climate Research Team"

from .dataset import UrbanHeatDataset
from .model import create_segmentation_model
from .train import train_model
from .inference import predict_land_cover
from .ndvi_baseline import calculate_ndvi, ndvi_segmentation
from .heat_risk import calculate_heat_risk, generate_vulnerability_score
from .visualize import create_interactive_map

__all__ = [
    "UrbanHeatDataset",
    "create_segmentation_model",
    "train_model",
    "predict_land_cover",
    "calculate_ndvi",
    "ndvi_segmentation",
    "calculate_heat_risk",
    "generate_vulnerability_score",
    "create_interactive_map"
]
