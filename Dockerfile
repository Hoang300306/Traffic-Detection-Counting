# Minimal CPU deployment image for the Traffic Detection & Counting API.
FROM python:3.11-slim

# OpenCV needs these system libs even in "headless" mode on Debian slim images
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Pre-download the default model at build time so the first API request
# isn't slowed down by a cold download.
RUN python -c "from ultralytics import YOLO; YOLO('models/yolo11n.pt')" || \
    python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"

EXPOSE 8000
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
