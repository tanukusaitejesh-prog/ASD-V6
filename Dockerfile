# Use standard full Python 3.11 image to ensure PyTorch and MediaPipe build cleanly
FROM python:3.11-slim

# Install system dependencies for OpenCV, ffmpeg, and MediaPipe
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    ffmpeg \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Upgrade pip and install wheel
RUN pip install --no-cache-dir --upgrade pip wheel setuptools

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy only the isolated training & inference pipeline code and preloaded weights
COPY . .

# Create active directories for file operations
RUN mkdir -p uploads results uploads/processed_npy

# Expose FastAPI server port
EXPOSE 8000

# Start uvicorn server via app.py
CMD ["python", "app.py"]
