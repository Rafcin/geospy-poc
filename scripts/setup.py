#!/usr/bin/env python3
"""
Setup script for Geospy service.
This script helps with initial setup and deployment.
"""

import os
import sys
import subprocess
from pathlib import Path

def run_command(command, description):
    """Run a command and print status."""
    print(f"\n🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        if e.stdout:
            print(f"stdout: {e.stdout}")
        if e.stderr:
            print(f"stderr: {e.stderr}")
        return False

def check_requirements():
    """Check if all required files and directories exist."""
    print("🔍 Checking requirements...")
    
    required_files = [
        "requirements.txt",
        "Dockerfile", 
        "docker-compose.yml",
        "main.py",
        "feature_extractor.py",
        "vector_db.py",
        "templates/index.html"
    ]
    
    missing_files = []
    for file_path in required_files:
        if not Path(file_path).exists():
            missing_files.append(file_path)
    
    if missing_files:
        print(f"❌ Missing required files: {missing_files}")
        return False
    
    # Check dataset directory
    dataset_dir = Path("image_data/top_50_us_cities")
    if not dataset_dir.exists():
        print(f"❌ Dataset directory not found: {dataset_dir}")
        return False
    
    # Count images
    image_files = list(dataset_dir.glob("*.jpg")) + list(dataset_dir.glob("*.jpeg")) + list(dataset_dir.glob("*.png"))
    print(f"📊 Found {len(image_files)} images in dataset")
    
    if len(image_files) == 0:
        print("❌ No images found in dataset directory")
        return False
    
    print("✅ All requirements checked")
    return True

def setup_directories():
    """Create necessary directories."""
    print("📁 Setting up directories...")
    
    directories = [
        "vectors",
        "models", 
        "logs",
        "static",
        "templates"
    ]
    
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        print(f"   Created: {directory}/")
    
    print("✅ Directories setup completed")

def install_dependencies():
    """Install Python dependencies."""
    print("📦 Installing Python dependencies...")
    
    if not run_command("pip install -r requirements.txt", "Installing requirements"):
        return False
    
    return True

def build_docker():
    """Build Docker image."""
    print("🐳 Building Docker image...")
    
    if not run_command("docker-compose build", "Building Docker image"):
        return False
    
    return True

def test_local_setup():
    """Test local Python setup."""
    print("🧪 Testing local Python setup...")
    
    try:
        # Test imports
        print("   Testing imports...")
        import torch
        import transformers
        import faiss
        import fastapi
        print(f"   PyTorch: {torch.__version__}")
        print(f"   Transformers: {transformers.__version__}")
        print(f"   FAISS: {faiss.__version__ if hasattr(faiss, '__version__') else 'installed'}")
        print(f"   FastAPI: {fastapi.__version__}")
        
        print("✅ Local setup test passed")
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def main():
    """Main setup function."""
    print("🚀 Geospy Setup")
    print("=" * 50)
    
    # Check requirements
    if not check_requirements():
        print("\n❌ Setup failed: Missing requirements")
        sys.exit(1)
    
    # Setup directories
    setup_directories()
    
    # Ask user for setup type
    print("\n🛠️  Setup Options:")
    print("1. Docker setup (recommended)")
    print("2. Local Python setup") 
    print("3. Both")
    print("4. Skip dependency installation")
    
    choice = input("\nSelect option (1-4): ").strip()
    
    if choice in ["1", "3"]:
        print("\n🐳 Setting up Docker environment...")
        if build_docker():
            print("\n✅ Docker setup completed successfully!")
            print("\n🎉 You can now run: docker-compose up")
        else:
            print("\n❌ Docker setup failed")
    
    if choice in ["2", "3"]:
        print("\n🐍 Setting up local Python environment...")
        if install_dependencies() and test_local_setup():
            print("\n✅ Local Python setup completed successfully!")
            print("\n🎉 You can now run: python main.py")
        else:
            print("\n❌ Local Python setup failed")
    
    if choice == "4":
        print("\n⏭️  Skipping dependency installation")
    
    print("\n" + "=" * 50)
    print("🎯 Setup Summary:")
    print("   - Web interface: http://localhost:8000")
    print("   - API docs: http://localhost:8000/docs")
    print("   - Test pipeline: python test_pipeline.py")
    print("   - Docker run: docker-compose up")
    print("   - Local run: python main.py")
    print("\n📖 See README.md for more details")

if __name__ == "__main__":
    main()