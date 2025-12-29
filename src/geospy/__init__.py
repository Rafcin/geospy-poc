"""
Geospy - AI-Powered Image Geolocation Service
"""

__version__ = "1.0.0"
__author__ = "Geospy Team"
__description__ = "AI-powered image geolocation using DINOv2 and RAG"

from .feature_extractor import DINOv2FeatureExtractor
from .vector_db import VectorDatabase, LocationMetadata
from .main import app

__all__ = [
    "DINOv2FeatureExtractor",
    "VectorDatabase", 
    "LocationMetadata",
    "app"
]