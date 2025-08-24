"""
FastAPI application for serving the fitness classification model.
"""
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Union
import uvicorn

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import joblib
import numpy as np

# Add src to path for imports
import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.infer import load_pipeline_and_threshold, predict_single, predict_batch, get_prediction_summary

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Fitness Classification API",
    description="API for predicting fitness classification based on health metrics",
    version="1.0.0"
)

# Global variables for model and threshold
pipeline = None
threshold = 0.5
model_loaded = False


class HealthResponse(BaseModel):
    """Health check response model."""
    status: str = Field(description="Service status")
    model_loaded: bool = Field(description="Whether the model is loaded")
    threshold: float = Field(description="Current classification threshold")


class PredictionRequest(BaseModel):
    """Single prediction request model."""
    age: float = Field(..., description="Age in years", ge=0, le=120)
    height_cm: float = Field(..., description="Height in centimeters", ge=100, le=250)
    weight_kg: float = Field(..., description="Weight in kilograms", ge=20, le=300)
    heart_rate: float = Field(..., description="Heart rate (bpm)", ge=40, le=200)
    blood_pressure: float = Field(..., description="Blood pressure (systolic)", ge=70, le=200)
    sleep_hours: float = Field(None, description="Sleep hours per day", ge=0, le=24)
    nutrition_quality: float = Field(..., description="Nutrition quality score", ge=0, le=10)
    activity_index: float = Field(..., description="Activity index", ge=0, le=10)
    smokes: Union[str, int] = Field(..., description="Smoking status (yes/no, 1/0)")
    gender: str = Field(..., description="Gender (M/F)")


class PredictionResponse(BaseModel):
    """Prediction response model."""
    probability: float = Field(..., description="Probability of being fit")
    label: int = Field(..., description="Predicted class (0=not fit, 1=fit)")
    threshold: float = Field(..., description="Classification threshold used")


class BatchPredictionRequest(BaseModel):
    """Batch prediction request model."""
    records: List[PredictionRequest] = Field(..., description="List of records to predict")


class BatchPredictionResponse(BaseModel):
    """Batch prediction response model."""
    predictions: List[Dict[str, Any]] = Field(..., description="List of prediction results")
    summary: Dict[str, Any] = Field(..., description="Summary statistics")


@app.on_event("startup")
async def startup_event():
    """Load model on startup."""
    global pipeline, threshold, model_loaded
    
    try:
        artifacts_dir = Path("artifacts")
        if artifacts_dir.exists():
            pipeline, threshold = load_pipeline_and_threshold(artifacts_dir)
            model_loaded = True
            logger.info("Model loaded successfully on startup")
        else:
            logger.warning("Artifacts directory not found. Model will need to be loaded manually.")
    except Exception as e:
        logger.error(f"Failed to load model on startup: {str(e)}")


@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint."""
    return {
        "message": "Fitness Classification API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if model_loaded else "model_not_loaded",
        model_loaded=model_loaded,
        threshold=threshold
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict_single_record(request: PredictionRequest):
    """
    Make prediction for a single record.
    
    Args:
        request: Single prediction request
        
    Returns:
        Prediction result
    """
    if not model_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Convert request to dictionary
        data = request.dict()
        
        # Make prediction
        result = predict_single(pipeline, threshold, data)
        
        if 'error' in result:
            raise HTTPException(status_code=400, detail=result['error'])
        
        return PredictionResponse(
            probability=result['proba'],
            label=result['label'],
            threshold=result['threshold']
        )
        
    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch_records(request: BatchPredictionRequest):
    """
    Make predictions for multiple records.
    
    Args:
        request: Batch prediction request
        
    Returns:
        Batch prediction results
    """
    if not model_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Convert requests to list of dictionaries
        records = [record.dict() for record in request.records]
        
        # Make predictions
        predictions = predict_batch(pipeline, threshold, records)
        
        # Get summary
        summary = get_prediction_summary(predictions)
        
        return BatchPredictionResponse(
            predictions=predictions,
            summary=summary
        )
        
    except Exception as e:
        logger.error(f"Batch prediction failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


@app.post("/predict/json")
async def predict_json_endpoint(request: Union[Dict[str, Any], List[Dict[str, Any]]]):
    """
    Flexible JSON prediction endpoint that accepts either single record or batch.
    
    Args:
        request: Single record dict or list of record dicts
        
    Returns:
        Prediction results
    """
    if not model_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        if isinstance(request, dict):
            # Single record
            result = predict_single(pipeline, threshold, request)
            return {"predictions": [result]}
        elif isinstance(request, list):
            # Batch records
            predictions = predict_batch(pipeline, threshold, request)
            summary = get_prediction_summary(predictions)
            return {"predictions": predictions, "summary": summary}
        else:
            raise HTTPException(status_code=400, detail="Invalid request format")
            
    except Exception as e:
        logger.error(f"JSON prediction failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"JSON prediction failed: {str(e)}")


@app.get("/model/info")
async def get_model_info():
    """Get information about the loaded model."""
    if not model_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        artifacts_dir = Path("artifacts")
        metrics_path = artifacts_dir / "metrics.json"
        
        if metrics_path.exists():
            with open(metrics_path, 'r') as f:
                metrics = json.load(f)
            
            return {
                "model_info": metrics.get('model_info', {}),
                "threshold": threshold,
                "feature_count": metrics.get('data_info', {}).get('total_features', 0)
            }
        else:
            return {
                "threshold": threshold,
                "model_loaded": True
            }
            
    except Exception as e:
        logger.error(f"Failed to get model info: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get model info: {str(e)}")


@app.post("/model/reload")
async def reload_model():
    """Reload the model from artifacts directory."""
    global pipeline, threshold, model_loaded
    
    try:
        artifacts_dir = Path("artifacts")
        pipeline, threshold = load_pipeline_and_threshold(artifacts_dir)
        model_loaded = True
        
        logger.info("Model reloaded successfully")
        return {"message": "Model reloaded successfully", "threshold": threshold}
        
    except Exception as e:
        logger.error(f"Failed to reload model: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to reload model: {str(e)}")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
