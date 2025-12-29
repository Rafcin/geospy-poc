#!/usr/bin/env python3
"""
Validation script to check if the Geospy service setup is correct.
This script tests all components without requiring full model loading.
"""

import os
import sys
from pathlib import Path
import json

def check_files():
    """Check if all required files exist."""
    print("🔍 Checking required files...")
    
    required_files = {
        "requirements.txt": "Python dependencies",
        "Dockerfile": "Docker configuration", 
        "docker-compose.yml": "Docker compose setup",
        "main.py": "FastAPI application",
        "feature_extractor.py": "DINOv2 feature extraction",
        "vector_db.py": "FAISS vector database",
        "test_pipeline.py": "Testing pipeline",
        "templates/index.html": "Web interface",
        "README.md": "Documentation"
    }
    
    missing = []
    for file_path, description in required_files.items():
        if Path(file_path).exists():
            print(f"  ✅ {file_path} - {description}")
        else:
            print(f"  ❌ {file_path} - {description} (MISSING)")
            missing.append(file_path)
    
    return len(missing) == 0

def check_dataset():
    """Check dataset availability."""
    print("\n📊 Checking dataset...")
    
    dataset_dir = Path("image_data/top_50_us_cities")
    if not dataset_dir.exists():
        print("  ❌ Dataset directory not found")
        return False
    
    # Count images by extension
    extensions = [".jpg", ".jpeg", ".png"]
    image_counts = {}
    total_images = 0
    
    for ext in extensions:
        images = list(dataset_dir.glob(f"*{ext}"))
        count = len(images)
        image_counts[ext] = count
        total_images += count
    
    print(f"  📁 Dataset directory: {dataset_dir}")
    print(f"  📈 Total images: {total_images}")
    for ext, count in image_counts.items():
        if count > 0:
            print(f"    {ext.upper()}: {count} images")
    
    if total_images == 0:
        print("  ❌ No images found in dataset")
        return False
    
    # Check filename format
    sample_images = list(dataset_dir.glob("*.jpg"))[:3]
    print("  📝 Sample filenames:")
    for img in sample_images:
        print(f"    {img.name}")
    
    # Test filename parsing
    from vector_db import VectorDatabase
    db = VectorDatabase()
    parsed_count = 0
    
    for img in sample_images:
        parsed = db.parse_filename(img.name)
        if parsed:
            parsed_count += 1
            city, lat, lon = parsed
            print(f"    ✅ Parsed: {city} ({lat}, {lon})")
        else:
            print(f"    ❌ Could not parse: {img.name}")
    
    success = parsed_count > 0
    print(f"  {'✅' if success else '❌'} Filename parsing: {parsed_count}/{len(sample_images)} successful")
    
    return success

def check_imports():
    """Check if all required modules can be imported."""
    print("\n📦 Checking Python imports...")
    
    required_modules = [
        ("torch", "PyTorch"),
        ("torchvision", "TorchVision"),  
        ("transformers", "Hugging Face Transformers"),
        ("fastapi", "FastAPI"),
        ("uvicorn", "Uvicorn"),
        ("PIL", "Pillow"),
        ("numpy", "NumPy"),
        ("faiss", "FAISS"),
        ("pydantic", "Pydantic")
    ]
    
    import_success = []
    
    for module_name, description in required_modules:
        try:
            __import__(module_name)
            print(f"  ✅ {module_name} - {description}")
            import_success.append(True)
        except ImportError as e:
            print(f"  ❌ {module_name} - {description} (NOT AVAILABLE: {e})")
            import_success.append(False)
    
    return all(import_success)

def check_custom_modules():
    """Check if custom modules can be imported."""
    print("\n🔧 Checking custom modules...")
    
    try:
        from feature_extractor import DINOv2FeatureExtractor
        print("  ✅ DINOv2FeatureExtractor imported successfully")
        fe_success = True
    except Exception as e:
        print(f"  ❌ DINOv2FeatureExtractor import failed: {e}")
        fe_success = False
    
    try:
        from vector_db import VectorDatabase, LocationMetadata
        print("  ✅ VectorDatabase imported successfully")
        vdb_success = True
    except Exception as e:
        print(f"  ❌ VectorDatabase import failed: {e}")
        vdb_success = False
    
    try:
        from main import app
        print("  ✅ FastAPI app imported successfully")
        app_success = True
    except Exception as e:
        print(f"  ❌ FastAPI app import failed: {e}")
        app_success = False
    
    return fe_success and vdb_success and app_success

def check_directories():
    """Check if all required directories exist or can be created."""
    print("\n📁 Checking directories...")
    
    required_dirs = [
        "vectors",
        "models", 
        "logs",
        "static",
        "templates"
    ]
    
    for directory in required_dirs:
        dir_path = Path(directory)
        if dir_path.exists():
            print(f"  ✅ {directory}/ exists")
        else:
            try:
                dir_path.mkdir(exist_ok=True)
                print(f"  ✅ {directory}/ created")
            except Exception as e:
                print(f"  ❌ {directory}/ could not be created: {e}")
                return False
    
    return True

def check_docker():
    """Check Docker configuration."""
    print("\n🐳 Checking Docker configuration...")
    
    # Check if docker-compose.yml is valid
    try:
        import yaml
        with open('docker-compose.yml', 'r') as f:
            docker_config = yaml.safe_load(f)
        
        if 'services' in docker_config and 'geospy' in docker_config['services']:
            print("  ✅ docker-compose.yml is valid")
        else:
            print("  ❌ docker-compose.yml missing required services")
            return False
            
    except ImportError:
        print("  ⚠️  PyYAML not installed, skipping docker-compose validation")
    except Exception as e:
        print(f"  ❌ docker-compose.yml validation failed: {e}")
        return False
    
    # Check Dockerfile
    dockerfile_path = Path("Dockerfile")
    if dockerfile_path.exists():
        print("  ✅ Dockerfile exists")
    else:
        print("  ❌ Dockerfile missing")
        return False
    
    return True

def generate_summary():
    """Generate validation summary."""
    print("\n" + "="*60)
    print("🎯 VALIDATION SUMMARY")
    print("="*60)
    
    all_checks = [
        ("Required Files", check_files),
        ("Dataset", check_dataset),
        ("Directories", check_directories), 
        ("Docker Configuration", check_docker),
        ("Python Imports", check_imports),
        ("Custom Modules", check_custom_modules)
    ]
    
    results = {}
    for check_name, check_func in all_checks:
        try:
            results[check_name] = check_func()
        except Exception as e:
            print(f"\n❌ {check_name} check failed with error: {e}")
            results[check_name] = False
    
    print(f"\n📋 Results:")
    for check_name, success in results.items():
        status = "✅ PASS" if success else "❌ FAIL" 
        print(f"   {check_name}: {status}")
    
    all_passed = all(results.values())
    overall_status = "✅ READY" if all_passed else "❌ NEEDS FIXES"
    
    print(f"\n🚀 Overall Status: {overall_status}")
    
    if all_passed:
        print("\n🎉 Your Geospy service is ready to run!")
        print("\nNext steps:")
        print("   1. Run with Docker: docker-compose up --build")
        print("   2. Or install deps: pip install -r requirements.txt")  
        print("   3. Then run locally: python main.py")
        print("   4. Access: http://localhost:8000")
    else:
        print("\n🔧 Please fix the failed checks before running the service.")
        
    return all_passed

if __name__ == "__main__":
    print("🔍 Geospy Service Validation")
    print("="*60)
    
    success = generate_summary()
    sys.exit(0 if success else 1)