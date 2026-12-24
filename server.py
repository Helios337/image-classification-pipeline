#!/usr/bin/env python3
"""
FastAPI inference server for image classification.
Provides API endpoints for prediction and model health checks.
"""

import io
import os
from pathlib import Path
import sys

import numpy as np
import torch
from PIL import Image, ImageOps
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import uvicorn

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.dataset import get_val_transforms
from src.models import load_checkpoint


# Initialize FastAPI app
app = FastAPI(title="Image Classification API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# Configuration from environment
MODEL_PATH = os.environ.get('MODEL_PATH', './checkpoints/best_model.pth')
DEVICE = os.environ.get('DEVICE', 'cpu')


# Load model on startup
@app.on_event("startup")
async def load_model():
    """Load the trained model when the application starts."""
    app.state.model = None
    app.state.model_type = None
    app.state.classes = []
    app.state.device = torch.device(DEVICE)

    if MODEL_PATH and Path(MODEL_PATH).exists():
        try:
            _load_model_from_checkpoint(MODEL_PATH)
            app.state.model_loaded = True
            print(f"Model loaded from {MODEL_PATH} ({len(app.state.classes)} classes)")
        except Exception as e:
            app.state.model_loaded = False
            print(f"Failed to load model from {MODEL_PATH}: {e}")
    else:
        app.state.model_loaded = False
        print(f"No model in '{MODEL_PATH}' yet. The server looks again at every request.")

    print(f"FastAPI application initialized (device={DEVICE})")


def _load_model_from_checkpoint(checkpoint_path: str) -> None:
    """Load the model, its class names and the image size it was trained with."""
    model, checkpoint = load_checkpoint(checkpoint_path, DEVICE)
    app.state.model = model
    app.state.model_type = checkpoint['model_type']
    app.state.classes = checkpoint['classes']
    app.state.transform = get_val_transforms(image_size=checkpoint['image_size'])


# Health check
@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": app.state.model_loaded if hasattr(app.state, 'model_loaded') else False,
        "device": DEVICE,
        "model_type": getattr(app.state, 'model_type', None),
        "num_classes": len(getattr(app.state, 'classes', [])),
    }


# Inference endpoint
@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    """
    Predict the class of an image.
    Returns JSON with predicted class and confidence scores.
    """
    if not (file.content_type or '').startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")

    try:
        image = Image.open(io.BytesIO(await file.read()))
        # Phones save a photo sideways, with a note about how to turn it.
        image_np = np.array(ImageOps.exif_transpose(image).convert("RGB"))
    except Exception:
        raise HTTPException(status_code=400, detail="This picture cannot be read. Try a JPG or PNG file.")

    try:
        # Lazy-load model on first request if not loaded at startup
        if app.state.model is None:
            if not MODEL_PATH or not Path(MODEL_PATH).exists():
                raise HTTPException(
                    status_code=503,
                    detail=f"There is no trained model in '{MODEL_PATH}'. "
                           f"Train one first, or set MODEL_PATH to your model."
                )
            _load_model_from_checkpoint(MODEL_PATH)
            app.state.model_loaded = True

        # Apply transforms
        transformed = app.state.transform(image=image_np)
        tensor_image = transformed['image'].unsqueeze(0).to(app.state.device)

        # Predict
        model = app.state.model
        classes = app.state.classes

        with torch.no_grad():
            outputs = model(tensor_image)
            probs = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probs, 1)

        predicted_idx = predicted.item()
        predicted_class = classes[predicted_idx] if classes else str(predicted_idx)

        # Generate confidence scores for all classes
        all_probs = probs.cpu().numpy()[0]
        confidence_scores = {
            classes[i] if classes else str(i): float(all_probs[i])
            for i in range(len(all_probs))
        }

        # Top-5 predictions
        top5_indices = probs.topk(min(5, len(classes))).indices[0].tolist()
        top5 = [
            {
                "class": classes[i] if classes else str(i),
                "confidence": float(all_probs[i])
            }
            for i in top5_indices
        ]

        return {
            "predicted_class": predicted_class,
            "predicted_class_index": predicted_idx,
            "confidence": float(confidence.item()),
            "top_5_predictions": top5,
            "confidence_scores": confidence_scores,
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")


@app.get("/", include_in_schema=False)
async def root():
    """A page for trying the model with your own picture."""
    return FileResponse(Path(__file__).parent / "index.html")


if __name__ == "__main__":
    port = int(os.environ.get('PORT', 8000))
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")
