FROM python:3.11-slim

# System libraries required by opencv/mediapipe (GUI-linked libs pulled in as
# transitive deps even though we request opencv-python-headless)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libxcb1 \
    libxcb-shm0 \
    libxcb-render0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000
CMD uvicorn backend:app --host 0.0.0.0 --port ${PORT:-8000}