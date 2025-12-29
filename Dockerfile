FROM python:3.11-slim as base

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY src/ ./src/
COPY templates/ ./templates/
COPY static/ ./static/
COPY image_data/ ./image_data/

# Create directories for runtime data
RUN mkdir -p /app/models /app/vectors /app/logs

# Set Python path
ENV PYTHONPATH=/app/src:/app

# Expose port
EXPOSE 8000

# Command to run the application
CMD ["uvicorn", "src.geospy.main:app", "--host", "0.0.0.0", "--port", "8000"]