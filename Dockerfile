# Smart AI CCTV Attendance System - Production Dockerfile
FROM python:3.11-slim

# Prevent Python from writing .pyc files and enable unbuffered output
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=5000 \
    CAMERA_URL=0

# Install OpenCV and system runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python requirements
COPY app/requirements-docker.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt \
    openpyxl \
    werkzeug

# Copy pre-cached ArcFace deep learning weights so container runs 100% offline
RUN mkdir -p /root/.deepface/weights /root/.keras
COPY root/.deepface/weights/arcface_weights.h5 /root/.deepface/weights/
COPY root/.keras/keras.json /root/.keras/

# Copy application files
COPY app/ /app/

# Create persistent storage directories
RUN mkdir -p /app/data /app/dataset /app/exports

EXPOSE 5000

# Run attendance server
CMD ["python", "server.py"]
