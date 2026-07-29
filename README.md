# Emotion Tracker

A simple FastAPI-based web app for detecting faces and predicting emotions from uploaded videos or live webcam frames.

## Features
- Face detection with MediaPipe BlazeFace
- Emotion classification with HSEmotion
- Upload video processing
- Live webcam streaming via WebSocket

## Project Structure
- `backend.py` - FastAPI backend and processing pipeline
- `pipeline.py` - standalone video processing script
- `static/` - frontend assets
- `requirements.txt` - Python dependencies

## Setup
1. Create and activate a virtual environment
   ```bash
   python -m venv venv
   .\venv\Scripts\activate
   ```
2. Install dependencies
   ```bash
   pip install -r requirements.txt
   ```

## Run the backend
```bash
uvicorn backend:app --reload --port 8000
```

## Run the pipeline on a video
```bash
python pipeline.py video.mp4
```

## Notes
- The first run will download the BlazeFace model file if it is not already present.
- The emotion model may also be downloaded when first used.
