# Geospy Project Structure

This document outlines the organized structure of the Geospy project.

## 📁 Directory Layout

```
geospy/
├── 🚀 start.sh                    # One-command setup script (Linux/Mac)
├── 🚀 start.bat                   # One-command setup script (Windows)
├── 📄 requirements.txt            # Python dependencies
├── 🐳 Dockerfile                  # Docker container configuration
├── 🐳 docker-compose.yml          # Docker compose orchestration
├── 📖 README.md                   # Main project documentation
├── 📋 PROJECT_STRUCTURE.md        # This file
│
├── 📦 src/                        # Source code
│   └── geospy/                    # Main application package
│       ├── __init__.py            # Package initialization
│       ├── main.py                # FastAPI application & REST endpoints
│       ├── feature_extractor.py   # DINOv2 feature extraction service
│       └── vector_db.py           # FAISS vector database & search
│
├── 🧪 tests/                      # Test suite
│   ├── __init__.py               # Tests package initialization
│   └── test_pipeline.py          # End-to-end pipeline testing
│
├── 🛠️ scripts/                    # Utility scripts
│   ├── setup.py                  # Interactive setup wizard
│   └── validate_setup.py         # Setup validation script
│
├── 🎨 templates/                  # Web interface templates
│   └── index.html                # Main web UI
│
├── 📊 image_data/                 # Dataset (provided by user)
│   └── top_50_us_cities/          # Geo-tagged city images
│       ├── Atlanta_(lat,lon).jpg
│       ├── Chicago_(lat,lon).jpg
│       └── ... (8000+ images)
│
├── 📁 models/                     # ML models cache (created at runtime)
├── 🗄️ vectors/                    # FAISS index storage (created at runtime)
├── 📋 logs/                       # Application logs (created at runtime)
└── 🎯 static/                     # Static web assets (created at runtime)
```

## 🏗️ Architecture Components

### Core Application (`src/geospy/`)
- **`main.py`** - FastAPI web service with REST endpoints
- **`feature_extractor.py`** - DINOv2 model wrapper for image feature extraction  
- **`vector_db.py`** - FAISS vector database for similarity search
- **`__init__.py`** - Package exports and version info

### Testing (`tests/`)
- **`test_pipeline.py`** - Complete end-to-end accuracy testing
- **`__init__.py`** - Test package initialization

### Scripts (`scripts/`)
- **`setup.py`** - Interactive setup wizard with dependency checking
- **`validate_setup.py`** - Comprehensive setup validation

### Configuration Files (Root)
- **`requirements.txt`** - Python package dependencies
- **`Dockerfile`** - Multi-stage Docker build configuration
- **`docker-compose.yml`** - Service orchestration with volumes

### Startup Scripts (Root)
- **`start.sh`** - One-command deployment for Linux/macOS
- **`start.bat`** - One-command deployment for Windows

## 🚀 Quick Start

### Option 1: One-Command Start (Recommended)

**Linux/macOS:**
```bash
./start.sh
```

**Windows:**
```cmd
start.bat
```

### Option 2: Manual Docker
```bash
docker-compose up --build
```

### Option 3: Local Development
```bash
pip install -r requirements.txt
cd src && python -m geospy.main
```

## 📋 Available Commands

The startup scripts support multiple commands:

```bash
./start.sh [command]
```

Commands:
- **(no command)** - Setup and start the service
- **stop** - Stop the running service
- **restart** - Restart the service
- **logs** - View service logs in real-time
- **status** - Show current service status
- **help** - Show usage information

## 🧪 Testing & Validation

### Run Pipeline Tests
```bash
cd tests
python test_pipeline.py
```

### Validate Setup
```bash
cd scripts  
python validate_setup.py
```

### Interactive Setup
```bash
cd scripts
python setup.py
```

## 📊 Runtime Data

These directories are created automatically:

- **`models/`** - Cached Hugging Face models (DINOv2)
- **`vectors/`** - FAISS index files and metadata
- **`logs/`** - Application and Docker logs
- **`static/`** - Generated static web assets

## 🔧 Configuration

### Environment Variables
- `PYTHONPATH=/app/src:/app` - Python module resolution
- `HF_HOME=/app/models` - Hugging Face cache location
- `TRANSFORMERS_CACHE=/app/models` - Transformers cache location

### Volume Mounts (Docker)
- `./image_data:/app/image_data` - Dataset access
- `./models:/app/models` - Model persistence  
- `./vectors:/app/vectors` - Index persistence
- `./logs:/app/logs` - Log persistence

## 🌐 Service Endpoints

- **`GET /`** - Web interface
- **`POST /predict`** - Image upload and location prediction
- **`GET /health`** - Service health check
- **`GET /stats`** - Database statistics  
- **`GET /cities`** - Available cities list
- **`GET /docs`** - API documentation (Swagger UI)

## 📦 Dependencies

### Core ML Stack
- PyTorch 2.0+ - Deep learning framework
- Transformers 4.35+ - Hugging Face model library
- FAISS - Vector similarity search
- Pillow - Image processing

### Web Framework  
- FastAPI - Modern Python web framework
- Uvicorn - ASGI web server
- Jinja2 - Template engine

### Development
- Python 3.11+ - Runtime environment
- Docker & Docker Compose - Containerization

This structure ensures clean separation of concerns, easy testing, and straightforward deployment.