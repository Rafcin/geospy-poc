#!/bin/bash

# Geospy - One-Command Setup and Start Script
# This script sets up and runs the Geospy service with minimal configuration

set -e  # Exit on any error

echo "🚀 Geospy - AI Image Geolocation Service"
echo "========================================"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if Docker is installed and running
check_docker() {
    print_status "Checking Docker installation..."
    
    if ! command -v docker &> /dev/null; then
        print_error "Docker is not installed. Please install Docker first:"
        echo "  - macOS: https://docs.docker.com/desktop/mac/install/"
        echo "  - Linux: https://docs.docker.com/engine/install/"
        echo "  - Windows: https://docs.docker.com/desktop/windows/install/"
        exit 1
    fi
    
    if ! command -v docker-compose &> /dev/null; then
        print_error "docker-compose is not installed. Please install docker-compose first."
        exit 1
    fi
    
    # Check if Docker daemon is running
    if ! docker info >/dev/null 2>&1; then
        print_error "Docker daemon is not running. Please start Docker first."
        exit 1
    fi
    
    print_success "Docker is installed and running"
}

# Check required files and directories
check_files() {
    print_status "Checking project structure..."
    
    required_files=(
        "requirements.txt"
        "Dockerfile" 
        "docker-compose.yml"
        "src/geospy/main.py"
        "src/geospy/feature_extractor.py"
        "src/geospy/vector_db.py"
        "templates/index.html"
    )
    
    missing_files=()
    
    for file in "${required_files[@]}"; do
        if [[ ! -f "$file" ]]; then
            missing_files+=("$file")
        fi
    done
    
    if [[ ${#missing_files[@]} -gt 0 ]]; then
        print_error "Missing required files:"
        for file in "${missing_files[@]}"; do
            echo "  - $file"
        done
        exit 1
    fi
    
    # Check dataset directory
    if [[ ! -d "image_data/locations" ]]; then
        print_error "Dataset directory 'image_data/locations' not found!"
        echo "Please ensure your dataset is in the correct location."
        exit 1
    fi
    
    # Count dataset images
    image_count=$(find image_data/locations -name "*.jpg" -o -name "*.jpeg" -o -name "*.png" | wc -l)
    if [[ $image_count -eq 0 ]]; then
        print_error "No images found in dataset directory!"
        exit 1
    fi
    
    print_success "Found $image_count images in dataset"
    print_success "All required files present"
}

# Create necessary directories
setup_directories() {
    print_status "Setting up directories..."
    
    directories=("models" "vectors" "logs" "static")
    
    for dir in "${directories[@]}"; do
        if [[ ! -d "$dir" ]]; then
            mkdir -p "$dir"
            print_status "Created directory: $dir/"
        fi
    done
    
    print_success "Directories setup complete"
}

# Build and start the service
start_service() {
    print_status "Building and starting Geospy service..."
    
    # Stop any existing containers
    print_status "Stopping any existing containers..."
    docker-compose down --remove-orphans 2>/dev/null || true
    
    # Build the image
    print_status "Building Docker image (this may take a few minutes on first run)..."
    if docker-compose build --no-cache; then
        print_success "Docker image built successfully"
    else
        print_error "Failed to build Docker image"
        exit 1
    fi
    
    # Start the service
    print_status "Starting Geospy service..."
    if docker-compose up -d; then
        print_success "Geospy service started successfully!"
    else
        print_error "Failed to start Geospy service"
        exit 1
    fi
    
    # Wait for service to be ready
    print_status "Waiting for service to initialize..."
    sleep 5
    
    # Check if service is healthy
    max_attempts=30
    attempt=1
    
    while [[ $attempt -le $max_attempts ]]; do
        if curl -s http://localhost:8001/health >/dev/null 2>&1; then
            print_success "Service is ready and healthy!"
            break
        fi
        
        if [[ $attempt -eq $max_attempts ]]; then
            print_warning "Service may still be initializing. Check logs with: docker-compose logs"
            break
        fi
        
        echo -n "."
        sleep 2
        ((attempt++))
    done
}

# Show usage information
show_info() {
    echo ""
    echo "🎉 Geospy Service is Running!"
    echo "============================="
    echo ""
    echo "📱 Web Interface:    http://localhost:8001"
    echo "📚 API Documentation: http://localhost:8001/docs" 
    echo "🔍 Health Check:     http://localhost:8001/health"
    echo ""
    echo "📋 Useful Commands:"
    echo "  View logs:         docker-compose logs -f"
    echo "  Stop service:      docker-compose down"
    echo "  Restart service:   docker-compose restart"
    echo "  View status:       docker-compose ps"
    echo ""
    echo "🧪 Testing:"
    echo "  Run tests:         cd tests && python test_pipeline.py"
    echo "  Validate setup:    cd scripts && python validate_setup.py"
    echo ""
}

# Handle command line arguments
case "${1:-}" in
    "stop")
        print_status "Stopping Geospy service..."
        docker-compose down
        print_success "Service stopped"
        exit 0
        ;;
    "restart")
        print_status "Restarting Geospy service..."
        docker-compose restart
        print_success "Service restarted"
        exit 0
        ;;
    "logs")
        docker-compose logs -f
        exit 0
        ;;
    "status")
        docker-compose ps
        exit 0
        ;;
    "dev")
        print_status "Starting in development mode (first 100 images only)..."
        export DEV_MODE=true
        ;;
    "help"|"-h"|"--help")
        echo "Usage: $0 [command]"
        echo ""
        echo "Commands:"
        echo "  (no command)  Setup and start the full service (8401 images)"
        echo "  dev           Start with first 100 images for quick testing"
        echo "  stop          Stop the service"
        echo "  restart       Restart the service" 
        echo "  logs          View service logs"
        echo "  status        Show service status"
        echo "  help          Show this help message"
        exit 0
        ;;
esac

# Main execution flow
main() {
    check_docker
    check_files
    setup_directories
    start_service
    show_info
}

# Run main function
main