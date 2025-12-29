from fastapi import FastAPI, UploadFile, File, HTTPException, Request, BackgroundTasks
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import uvicorn
from PIL import Image
import io
import logging
from typing import List, Dict, Any
import os
import asyncio
from contextlib import asynccontextmanager

from .feature_extractor import DINOv2FeatureExtractor
from .vector_db import VectorDatabase

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global variables for model and database
feature_extractor: DINOv2FeatureExtractor = None
vector_db: VectorDatabase = None
indexing_status = {
    "is_indexing": False,
    "progress": 0,
    "total": 0,
    "status": "ready"
}

async def build_index_async():
    """Build index in background task."""
    global feature_extractor, vector_db, indexing_status
    
    try:
        indexing_status["is_indexing"] = True
        indexing_status["status"] = "indexing"
        logger.info("Starting background indexing...")
        
        # Determine image directory and mode
        image_dir = "image_data/locations"
        dev_mode = os.getenv('DEV_MODE', 'false').lower() == 'true'
        
        if dev_mode:
            logger.info("Development mode: Using first 100 images only")
            # Create temporary dev dataset
            os.makedirs("image_data/dev_temp", exist_ok=True)
            from pathlib import Path
            source_images = sorted(Path(image_dir).glob("*.jpg"))[:100]
            for img in source_images:
                import shutil
                shutil.copy2(img, f"image_data/dev_temp/{img.name}")
            image_dir = "image_data/dev_temp"
        
        if os.path.exists(image_dir):
            # Get total count first
            from pathlib import Path
            total_images = len([p for ext in ['*.jpg', '*.jpeg', '*.png'] for p in Path(image_dir).glob(ext)])
            indexing_status["total"] = total_images
            
            # Build index with progress tracking
            vector_db.build_index_with_progress(image_dir, feature_extractor, indexing_status)
            logger.info("Background indexing completed!")
            indexing_status["status"] = "completed"
        else:
            logger.error(f"Dataset directory not found: {image_dir}")
            indexing_status["status"] = "error"
            
    except Exception as e:
        logger.error(f"Background indexing failed: {e}")
        indexing_status["status"] = "error"
    finally:
        indexing_status["is_indexing"] = False

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize models and database on startup."""
    global feature_extractor, vector_db, indexing_status
    
    try:
        logger.info("Initializing Geospy service...")
        
        # Initialize feature extractor first
        logger.info("Loading DINOv2 model...")
        feature_extractor = DINOv2FeatureExtractor()
        
        # Initialize vector database
        logger.info("Loading vector database...")
        vector_db = VectorDatabase()
        
        # Try to load existing index
        if vector_db.load():
            logger.info("Existing index loaded successfully!")
            indexing_status["status"] = "ready"
        else:
            logger.info("No existing index found. Starting background indexing...")
            # Start indexing task asynchronously - this won't block
            import threading
            def start_indexing():
                import asyncio
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                loop.run_until_complete(build_index_async())
                loop.close()
            
            indexing_thread = threading.Thread(target=start_indexing, daemon=True)
            indexing_thread.start()
            logger.info("Background indexing thread started")
        
        logger.info("Geospy service initialized successfully!")
        
    except Exception as e:
        logger.error(f"Failed to initialize service: {e}")
        raise
    
    yield
    
    # Cleanup (if needed)
    logger.info("Shutting down Geospy service...")

app = FastAPI(
    title="Geospy Service",
    description="AI-powered image geolocation using DINOv2 and RAG",
    version="1.0.0",
    lifespan=lifespan
)


# Mount static files
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

# Templates
os.makedirs("templates", exist_ok=True)
templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Serve the main web interface."""
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    global feature_extractor, vector_db, indexing_status
    
    if feature_extractor is None:
        raise HTTPException(status_code=503, detail="Model not ready")
    
    # Get database stats if available
    db_stats = {}
    if vector_db is not None:
        db_stats = vector_db.get_stats()
    
    return {
        "status": "healthy",
        "model_loaded": feature_extractor is not None,
        "database_loaded": db_stats.get("status") == "loaded",
        "indexing_status": indexing_status,
        "database_stats": db_stats
    }

@app.get("/indexing-status")
async def get_indexing_status():
    """Get current indexing progress."""
    global indexing_status
    return indexing_status

@app.post("/predict")
async def predict_location(file: UploadFile = File(...)):
    """
    Predict the location of an uploaded image.
    
    Args:
        file: Uploaded image file
        
    Returns:
        JSON with location predictions and confidence scores
    """
    global feature_extractor, vector_db, indexing_status
    
    if feature_extractor is None:
        raise HTTPException(status_code=503, detail="Model not ready")
    
    if vector_db is None or indexing_status["is_indexing"]:
        raise HTTPException(status_code=503, detail="Database is still indexing. Please wait.")
    
    # Check if database is loaded
    db_stats = vector_db.get_stats()
    if db_stats.get("status") != "loaded":
        raise HTTPException(status_code=503, detail="Database not ready")
    
    # Validate file type
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Read and process image
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data)).convert('RGB')
        
        # Extract features
        logger.info(f"Extracting features from uploaded image: {file.filename}")
        features = feature_extractor.extract_features(image, aggregation='gem')
        
        # Search for similar locations
        results = vector_db.search(features, k=3)
        
        # Format results
        predictions = []
        for location, similarity in results:
            predictions.append({
                "city": location.city,
                "latitude": location.latitude,
                "longitude": location.longitude,
                "confidence": float(similarity),
                "filename": location.filename,
                "image_url": f"/image/{location.filename}"
            })
        
        logger.info(f"Found {len(predictions)} predictions for {file.filename}")
        
        return {
            "success": True,
            "filename": file.filename,
            "predictions": predictions,
            "message": f"Found {len(predictions)} similar locations"
        }
        
    except Exception as e:
        logger.error(f"Error processing image {file.filename}: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

@app.get("/stats")
async def get_statistics():
    """Get database statistics."""
    global vector_db
    
    if vector_db is None:
        raise HTTPException(status_code=503, detail="Database not ready")
    
    return vector_db.get_stats()

@app.get("/cities")
async def get_cities():
    """Get list of available cities in the database."""
    global vector_db
    
    if vector_db is None:
        raise HTTPException(status_code=503, detail="Database not ready")
    
    stats = vector_db.get_stats()
    if stats["status"] != "loaded":
        raise HTTPException(status_code=503, detail="Database not loaded")
    
    return {
        "cities": list(stats["cities"].keys()),
        "total_cities": stats["unique_cities"],
        "total_images": stats["total_images"]
    }

@app.get("/image/{filename}")
async def get_reference_image(filename: str):
    """Serve reference images from the dataset."""
    # Security: only allow images from our dataset
    if not filename.endswith(('.jpg', '.jpeg', '.png')):
        raise HTTPException(status_code=400, detail="Invalid file type")
    
    # Check both main dataset and dev temp
    possible_paths = [
        f"image_data/locations/{filename}",
        f"image_data/dev_temp/{filename}"
    ]
    
    for image_path in possible_paths:
        if os.path.exists(image_path):
            return FileResponse(
                image_path,
                media_type="image/jpeg",
                headers={"Cache-Control": "public, max-age=3600"}
            )
    
    raise HTTPException(status_code=404, detail="Image not found")

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )