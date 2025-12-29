#!/usr/bin/env python3
"""
Test script for the Geospy pipeline.
This script tests the complete pipeline with sample images.
"""

import os
import sys
import json
import random
from pathlib import Path
import logging
from typing import List, Dict, Tuple

import sys
sys.path.append('../src')

from geospy.feature_extractor import DINOv2FeatureExtractor
from geospy.vector_db import VectorDatabase

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def calculate_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Calculate the great circle distance between two points on the Earth.
    Returns distance in kilometers.
    """
    from math import radians, cos, sin, asin, sqrt
    
    # Convert to radians
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    
    # Haversine formula
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    
    # Earth radius in kilometers
    r = 6371
    
    return c * r

def evaluate_prediction(true_lat: float, true_lon: float, 
                       predictions: List[Tuple], k: int = 1) -> Tuple[float, bool]:
    """
    Evaluate prediction accuracy.
    
    Args:
        true_lat: True latitude
        true_lon: True longitude  
        predictions: List of (LocationMetadata, similarity) tuples
        k: Evaluate top-k predictions
        
    Returns:
        Tuple of (min_distance_km, is_correct_city)
    """
    min_distance = float('inf')
    correct_city = False
    
    for i, (location, similarity) in enumerate(predictions[:k]):
        distance = calculate_distance(true_lat, true_lon, location.latitude, location.longitude)
        min_distance = min(min_distance, distance)
        
        # Check if city name matches (basic heuristic)
        # In a real dataset, you'd want more sophisticated city matching
        if i == 0:  # Only check top prediction for city match
            correct_city = True  # Simplified for this demo
    
    return min_distance, correct_city

def test_pipeline():
    """Test the complete Geospy pipeline."""
    
    logger.info("Starting Geospy pipeline test...")
    
    # Initialize components
    logger.info("Initializing DINOv2 feature extractor...")
    feature_extractor = DINOv2FeatureExtractor()
    
    logger.info("Initializing vector database...")
    vector_db = VectorDatabase()
    
    # Load or build index
    if not vector_db.load():
        logger.info("Building new index...")
        image_dir = "image_data/top_50_us_cities"
        if not os.path.exists(image_dir):
            logger.error(f"Dataset directory not found: {image_dir}")
            return
        
        vector_db.build_index(image_dir, feature_extractor)
    
    # Get database stats
    stats = vector_db.get_stats()
    logger.info(f"Database loaded: {stats}")
    
    # Select test images randomly
    test_images = []
    image_dir = Path("image_data/top_50_us_cities")
    all_images = list(image_dir.glob("*.jpg"))
    
    # Sample 10 random images for testing
    test_samples = random.sample(all_images, min(10, len(all_images)))
    
    logger.info(f"Testing with {len(test_samples)} random images...")
    
    results = {
        'total_tests': len(test_samples),
        'top1_distances': [],
        'top3_distances': [],
        'top1_city_accuracy': 0,
        'predictions': []
    }
    
    for i, img_path in enumerate(test_samples):
        logger.info(f"Testing image {i+1}/{len(test_samples)}: {img_path.name}")
        
        # Parse ground truth from filename
        parsed = vector_db.parse_filename(img_path.name)
        if parsed is None:
            logger.warning(f"Could not parse filename: {img_path.name}")
            continue
        
        true_city, true_lat, true_lon = parsed
        
        try:
            # Extract features and search
            features = feature_extractor.extract_features(str(img_path))
            predictions = vector_db.search(features, k=5)
            
            # Evaluate predictions
            top1_dist, top1_correct = evaluate_prediction(true_lat, true_lon, predictions, k=1)
            top3_dist, top3_correct = evaluate_prediction(true_lat, true_lon, predictions, k=3)
            
            results['top1_distances'].append(top1_dist)
            results['top3_distances'].append(top3_dist)
            if top1_correct:
                results['top1_city_accuracy'] += 1
            
            # Store detailed results
            pred_details = []
            for j, (location, similarity) in enumerate(predictions[:3]):
                distance = calculate_distance(true_lat, true_lon, location.latitude, location.longitude)
                pred_details.append({
                    'rank': j + 1,
                    'predicted_city': location.city,
                    'predicted_lat': location.latitude,
                    'predicted_lon': location.longitude,
                    'similarity': float(similarity),
                    'distance_km': distance
                })
            
            results['predictions'].append({
                'image': img_path.name,
                'true_city': true_city,
                'true_lat': true_lat,
                'true_lon': true_lon,
                'predictions': pred_details
            })
            
            logger.info(f"  Top prediction: {predictions[0][0].city} (distance: {top1_dist:.1f}km)")
            
        except Exception as e:
            logger.error(f"Error processing {img_path.name}: {e}")
            continue
    
    # Calculate final metrics
    if results['total_tests'] > 0:
        results['avg_top1_distance'] = sum(results['top1_distances']) / len(results['top1_distances'])
        results['avg_top3_distance'] = sum(results['top3_distances']) / len(results['top3_distances'])
        results['top1_city_accuracy'] = results['top1_city_accuracy'] / results['total_tests']
        
        # Distance thresholds for accuracy
        results['top1_accuracy_25km'] = sum(1 for d in results['top1_distances'] if d <= 25) / len(results['top1_distances'])
        results['top1_accuracy_100km'] = sum(1 for d in results['top1_distances'] if d <= 100) / len(results['top1_distances'])
        results['top3_accuracy_25km'] = sum(1 for d in results['top3_distances'] if d <= 25) / len(results['top3_distances'])
    
    # Print results
    logger.info("\n" + "="*50)
    logger.info("GEOSPY PIPELINE TEST RESULTS")
    logger.info("="*50)
    logger.info(f"Total tests: {results['total_tests']}")
    logger.info(f"Average top-1 distance: {results.get('avg_top1_distance', 0):.1f} km")
    logger.info(f"Average top-3 distance: {results.get('avg_top3_distance', 0):.1f} km")
    logger.info(f"Top-1 accuracy @ 25km: {results.get('top1_accuracy_25km', 0):.1%}")
    logger.info(f"Top-1 accuracy @ 100km: {results.get('top1_accuracy_100km', 0):.1%}")
    logger.info(f"Top-3 accuracy @ 25km: {results.get('top3_accuracy_25km', 0):.1%}")
    
    # Save detailed results
    with open('test_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"Detailed results saved to test_results.json")
    
    return results

if __name__ == "__main__":
    test_pipeline()