#!/usr/bin/env python3
"""
FastAPI inference server for image classification.
Provides API endpoints for prediction and model health checks.
"""

import io
import os
from pathlib import Path
import sys
from typing import Optional

import numpy as np
import torch
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.dataset import get_val_transforms
from src.models import CustomResNet, CNNClassifier


# Initialize FastAPI app
app = FastAPI(title="Image Classification API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# Configuration from environment
MODEL_PATH = os.environ.get('MODEL_PATH', '')
DATASET_TYPE = os.environ.get('DATASET_TYPE', 'cifar100')
DATA_DIR = os.environ.get('DATA_DIR', './data')
MODEL_TYPE = os.environ.get('MODEL_TYPE', 'resnet')
DEVICE = os.environ.get('DEVICE', 'cpu')


# Load model on startup
@app.on_event("startup")
async def load_model():
    """Load the trained model when the application starts."""
    app.state.config = {
        'model_type': MODEL_TYPE,
        'model_path': MODEL_PATH,
        'device': DEVICE,
    }
    app.state.model = None
    app.state.classes = []
    app.state.device = torch.device(DEVICE)
    app.state.transform = get_val_transforms(image_size=224)

    if MODEL_PATH and Path(MODEL_PATH).exists():
        try:
            _, num_classes = _load_model_from_checkpoint(MODEL_PATH)
            app.state.model_loaded = True
            print(f"Model loaded from {MODEL_PATH} ({num_classes} classes)")
        except Exception as e:
            app.state.model_loaded = False
            print(f"Failed to load model from {MODEL_PATH}: {e}")
    else:
        app.state.model_loaded = False
        if MODEL_PATH:
            print(f"Model path set but not found: {MODEL_PATH}")
        else:
            print("No MODEL_PATH set — model will load on first request")

    print(f"FastAPI application initialized (device={DEVICE})")


def _load_model_from_checkpoint(checkpoint_path: str) -> tuple:
    """Load model from checkpoint file, return (model, num_classes)."""
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    classes = checkpoint.get('classes', [])
    num_classes = len(classes) if classes else checkpoint.get('num_classes', 10)

    if MODEL_TYPE == 'resnet':
        model = CustomResNet(num_classes=num_classes, dropout_rate=0.5)
    elif MODEL_TYPE == 'cnn_classifier':
        model = CNNClassifier(num_classes=num_classes, dropout_rate=0.5, pretrained=False)
    else:
        raise ValueError(f"Invalid model_type: {MODEL_TYPE}")

    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(app.state.device)
    model.eval()

    app.state.model = model
    app.state.classes = classes
    app.state.num_classes = num_classes

    return model, num_classes


# Health check
@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": app.state.model_loaded if hasattr(app.state, 'model_loaded') else False,
        "device": DEVICE,
        "model_type": MODEL_TYPE,
        "num_classes": getattr(app.state, 'num_classes', 0),
    }


# Inference endpoint
@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    """
    Predict the class of an image.
    Returns JSON with predicted class and confidence scores.
    """
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")

    try:
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
        image_np = np.array(image)

        # Lazy-load model on first request if not loaded at startup
        if app.state.model is None:
            if not MODEL_PATH or not Path(MODEL_PATH).exists():
                raise HTTPException(
                    status_code=500,
                    detail=f"Model checkpoint not found at '{MODEL_PATH}'. "
                           f"Set MODEL_PATH environment variable or train a model first."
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


# Root endpoint
@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "name": "Image Classification API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "predict": "/predict (POST multipart file)",
            "docs": "/docs",
        },
        "model_loaded": getattr(app.state, 'model_loaded', False),
        "model_type": MODEL_TYPE,
    }


if __name__ == "__main__":
    port = int(os.environ.get('PORT', 8000))
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")