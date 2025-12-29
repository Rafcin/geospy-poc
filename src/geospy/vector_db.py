import faiss
import numpy as np
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
from dataclasses import dataclass

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class LocationMetadata:
    city: str
    latitude: float
    longitude: float
    filename: str
    image_path: str

class VectorDatabase:
    def __init__(self, index_path: str = "vectors/faiss.index", 
                 metadata_path: str = "vectors/metadata.json"):
        """
        Initialize FAISS vector database for location search.
        
        Args:
            index_path: Path to save/load FAISS index
            metadata_path: Path to save/load metadata JSON
        """
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.index: Optional[faiss.Index] = None
        self.metadata: List[LocationMetadata] = []
        self.feature_dim: Optional[int] = None
        
        # Ensure directories exist
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        os.makedirs(os.path.dirname(metadata_path), exist_ok=True)
    
    def parse_filename(self, filename: str) -> Optional[Tuple[str, float, float]]:
        """
        Parse city name and coordinates from filename.
        Expected format: "CityName_ (latitude, longitude).jpg"
        
        Args:
            filename: Image filename
            
        Returns:
            Tuple of (city, latitude, longitude) or None if parsing fails
        """
        # Pattern to match: "CityName_ (lat, lon).jpg"
        pattern = r"([^_]+)_\s*\(([^,]+),\s*([^)]+)\)\.jpg"
        match = re.match(pattern, filename)
        
        if match:
            city = match.group(1).strip()
            try:
                lat = float(match.group(2).strip())
                lon = float(match.group(3).strip())
                return city, lat, lon
            except ValueError:
                logger.warning(f"Could not parse coordinates from filename: {filename}")
                return None
        else:
            logger.warning(f"Filename does not match expected pattern: {filename}")
            return None
    
    def build_index(self, image_dir: str, feature_extractor, aggregation: str = 'gem'):
        """
        Build FAISS index from images in directory.
        
        Args:
            image_dir: Directory containing images
            feature_extractor: DINOv2FeatureExtractor instance
            aggregation: Feature aggregation method
        """
        logger.info(f"Building index from images in: {image_dir}")
        
        # Get all image files
        image_paths = []
        metadata = []
        
        for ext in ['*.jpg', '*.jpeg', '*.png']:
            image_paths.extend(Path(image_dir).glob(ext))
        
        logger.info(f"Found {len(image_paths)} images")
        
        # Extract features and metadata
        features_list = []
        valid_metadata = []
        
        for img_path in image_paths:
            filename = img_path.name
            
            # Parse metadata from filename
            parsed = self.parse_filename(filename)
            if parsed is None:
                continue
            
            city, lat, lon = parsed
            
            try:
                # Extract features
                features = feature_extractor.extract_features(str(img_path), aggregation)
                features_list.append(features)
                
                # Store metadata
                valid_metadata.append(LocationMetadata(
                    city=city,
                    latitude=lat,
                    longitude=lon,
                    filename=filename,
                    image_path=str(img_path)
                ))
                
                if len(features_list) % 50 == 0:
                    logger.info(f"Processed {len(features_list)} images...")
                    
            except Exception as e:
                logger.error(f"Error processing {img_path}: {e}")
                continue
        
        if not features_list:
            raise ValueError("No valid images found to index")
        
        # Convert to numpy array
        features_array = np.array(features_list).astype(np.float32)
        self.feature_dim = features_array.shape[1]
        
        logger.info(f"Extracted features for {len(features_list)} images. Feature dim: {self.feature_dim}")
        
        # Build FAISS index
        # Using IndexFlatIP for inner product (cosine similarity with normalized vectors)
        self.index = faiss.IndexFlatIP(self.feature_dim)
        self.index.add(features_array)
        self.metadata = valid_metadata
        
        logger.info(f"Built FAISS index with {self.index.ntotal} vectors")
        
        # Save index and metadata
        self.save()
    
    def build_index_with_progress(self, image_dir: str, feature_extractor, progress_status: dict, aggregation: str = 'gem'):
        """
        Build FAISS index from images with progress tracking.
        
        Args:
            image_dir: Directory containing images
            feature_extractor: DINOv2FeatureExtractor instance
            progress_status: Dictionary to update with progress
            aggregation: Feature aggregation method
        """
        logger.info(f"Building index from images in: {image_dir}")
        
        # Get all image files
        image_paths = []
        metadata = []
        
        for ext in ['*.jpg', '*.jpeg', '*.png']:
            image_paths.extend(Path(image_dir).glob(ext))
        
        logger.info(f"Found {len(image_paths)} images")
        progress_status["total"] = len(image_paths)
        
        # Extract features and metadata
        features_list = []
        valid_metadata = []
        
        for i, img_path in enumerate(image_paths):
            filename = img_path.name
            
            # Parse metadata from filename
            parsed = self.parse_filename(filename)
            if parsed is None:
                continue
            
            city, lat, lon = parsed
            
            try:
                # Extract features
                features = feature_extractor.extract_features(str(img_path), aggregation)
                features_list.append(features)
                
                # Store metadata
                valid_metadata.append(LocationMetadata(
                    city=city,
                    latitude=lat,
                    longitude=lon,
                    filename=filename,
                    image_path=str(img_path)
                ))
                
                # Update progress
                progress_status["progress"] = len(features_list)
                
                if len(features_list) % 50 == 0:
                    logger.info(f"Processed {len(features_list)} images...")
                    
            except Exception as e:
                logger.error(f"Error processing {img_path}: {e}")
                continue
        
        if len(features_list) == 0:
            raise ValueError("No valid images found")
        
        # Convert to numpy array and normalize for cosine similarity
        features_array = np.vstack(features_list)
        # L2 normalize for cosine similarity
        features_array = features_array / np.linalg.norm(features_array, axis=1, keepdims=True)
        
        self.feature_dim = features_array.shape[1]
        
        logger.info(f"Extracted features for {len(features_list)} images. Feature dim: {self.feature_dim}")
        
        # Build FAISS index
        # Using IndexFlatIP for inner product (cosine similarity with normalized vectors)
        self.index = faiss.IndexFlatIP(self.feature_dim)
        self.index.add(features_array)
        self.metadata = valid_metadata
        
        logger.info(f"Built FAISS index with {self.index.ntotal} vectors")
        
        # Save index and metadata
        self.save()
        progress_status["status"] = "completed"
    
    def save(self):
        """Save FAISS index and metadata to disk."""
        if self.index is None:
            raise ValueError("No index to save")
        
        logger.info(f"Saving index to {self.index_path}")
        faiss.write_index(self.index, self.index_path)
        
        # Save metadata as JSON
        metadata_dict = {
            'feature_dim': self.feature_dim,
            'total_vectors': len(self.metadata),
            'locations': [
                {
                    'city': loc.city,
                    'latitude': loc.latitude,
                    'longitude': loc.longitude,
                    'filename': loc.filename,
                    'image_path': loc.image_path
                }
                for loc in self.metadata
            ]
        }
        
        with open(self.metadata_path, 'w') as f:
            json.dump(metadata_dict, f, indent=2)
        
        logger.info(f"Saved metadata for {len(self.metadata)} locations")
    
    def load(self) -> bool:
        """
        Load FAISS index and metadata from disk.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            if not os.path.exists(self.index_path) or not os.path.exists(self.metadata_path):
                logger.warning("Index or metadata file not found")
                return False
            
            # Load FAISS index
            self.index = faiss.read_index(self.index_path)
            self.feature_dim = self.index.d
            
            # Load metadata
            with open(self.metadata_path, 'r') as f:
                metadata_dict = json.load(f)
            
            self.metadata = [
                LocationMetadata(
                    city=loc['city'],
                    latitude=loc['latitude'],
                    longitude=loc['longitude'],
                    filename=loc['filename'],
                    image_path=loc['image_path']
                )
                for loc in metadata_dict['locations']
            ]
            
            logger.info(f"Loaded index with {self.index.ntotal} vectors, {len(self.metadata)} locations")
            return True
            
        except Exception as e:
            logger.error(f"Error loading index: {e}")
            return False
    
    def search(self, query_features: np.ndarray, k: int = 5) -> List[Tuple[LocationMetadata, float]]:
        """
        Search for similar locations using query features.
        
        Args:
            query_features: Query feature vector [feature_dim]
            k: Number of results to return
            
        Returns:
            List of (LocationMetadata, similarity_score) tuples
        """
        if self.index is None:
            raise ValueError("Index not loaded. Call load() first.")
        
        # Ensure query features are 2D and float32
        if query_features.ndim == 1:
            query_features = query_features.reshape(1, -1)
        query_features = query_features.astype(np.float32)
        
        # Search
        similarities, indices = self.index.search(query_features, k)
        
        # Return results with metadata
        results = []
        for sim, idx in zip(similarities[0], indices[0]):
            if idx < len(self.metadata):
                results.append((self.metadata[idx], float(sim)))
        
        return results
    
    def get_stats(self) -> Dict:
        """Get database statistics."""
        if self.index is None:
            return {"status": "not_loaded"}
        
        cities = {}
        for loc in self.metadata:
            cities[loc.city] = cities.get(loc.city, 0) + 1
        
        return {
            "status": "loaded",
            "total_images": len(self.metadata),
            "feature_dim": self.feature_dim,
            "unique_cities": len(cities),
            "cities": cities
        }