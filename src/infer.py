"""
Inference utilities for the fitness classification project.
"""
import json
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Union
import logging
from pathlib import Path
import joblib

from .config import NUMERICAL_FEATURES, CATEGORICAL_FEATURES
from .preprocess import normalize_smokes

logger = logging.getLogger(__name__)


def load_pipeline_and_threshold(artifacts_dir: Path):
    """
    Load the trained pipeline and threshold.
    
    Args:
        artifacts_dir: Path to artifacts directory
        
    Returns:
        Tuple of (pipeline, threshold)
    """
    pipeline_path = artifacts_dir / "pipeline.joblib"
    metrics_path = artifacts_dir / "metrics.json"
    
    if not pipeline_path.exists():
        raise FileNotFoundError(f"Pipeline not found at {pipeline_path}")
    if not metrics_path.exists():
        raise FileNotFoundError(f"Metrics not found at {metrics_path}")
    
    # Load pipeline and threshold
    pipeline = joblib.load(pipeline_path)
    with open(metrics_path, 'r') as f:
        metrics = json.load(f)
    
    threshold = metrics.get('test_metrics', {}).get('best_threshold', 0.5)
    
    logger.info(f"Loaded pipeline from {pipeline_path}")
    logger.info(f"Using threshold: {threshold}")
    
    return pipeline, threshold


def validate_input_data(data: Dict[str, Any]) -> bool:
    """
    Validate input data for prediction.
    
    Args:
        data: Input data dictionary
        
    Returns:
        True if valid, False otherwise
    """
    required_features = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    
    # Check if all required features are present
    missing_features = [feat for feat in required_features if feat not in data]
    if missing_features:
        logger.warning(f"Missing features: {missing_features}")
        return False
    
    # Check data types
    for feature in NUMERICAL_FEATURES:
        if feature in data:
            try:
                float(data[feature])
            except (ValueError, TypeError):
                logger.warning(f"Invalid numerical value for {feature}: {data[feature]}")
                return False
    
    return True


def preprocess_single_record(data: Dict[str, Any]) -> pd.DataFrame:
    """
    Preprocess a single record for prediction.
    
    Args:
        data: Input data dictionary
        
    Returns:
        Preprocessed DataFrame
    """
    # Convert to DataFrame
    df = pd.DataFrame([data])
    
    # Normalize smokes column (same as training)
    df = normalize_smokes(df)
    
    # Ensure correct column order - pipeline will handle the rest
    feature_cols = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    df = df[feature_cols]
    
    return df


def predict_single(pipeline, threshold: float, data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Make prediction for a single record.
    
    Args:
        pipeline: Trained pipeline
        threshold: Classification threshold
        data: Input data dictionary
        
    Returns:
        Prediction result dictionary
    """
    try:
        # Validate input
        if not validate_input_data(data):
            return {
                'error': 'Invalid input data',
                'proba': None,
                'label': None
            }
        
        # Preprocess data
        df = preprocess_single_record(data)
        
        # Make prediction using the pipeline (which includes preprocessing)
        proba = pipeline.predict_proba(df)[0, 1]
        label = int(proba >= threshold)
        
        return {
            'proba': float(proba),
            'label': label,
            'threshold': float(threshold)
        }
        
    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}")
        return {
            'error': str(e),
            'proba': None,
            'label': None
        }


def predict_batch(pipeline, threshold: float, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Make predictions for multiple records.
    
    Args:
        pipeline: Trained pipeline
        threshold: Classification threshold
        records: List of input data dictionaries
        
    Returns:
        List of prediction result dictionaries
    """
    results = []
    
    for i, record in enumerate(records):
        try:
            result = predict_single(pipeline, threshold, record)
            result['record_id'] = i
            results.append(result)
        except Exception as e:
            logger.error(f"Failed to predict record {i}: {str(e)}")
            results.append({
                'record_id': i,
                'error': str(e),
                'proba': None,
                'label': None
            })
    
    return results


def predict_json(samples: List[Dict[str, Any]], artifacts_dir: str = "artifacts") -> List[Dict[str, Any]]:
    """
    Helper function to make predictions from JSON samples.
    
    Args:
        samples: List of sample dictionaries
        artifacts_dir: Path to artifacts directory
        
    Returns:
        List of prediction results
    """
    try:
        pipeline, threshold = load_pipeline_and_threshold(Path(artifacts_dir))
        
        if len(samples) == 1:
            # Single prediction
            result = predict_single(pipeline, threshold, samples[0])
            return [result]
        else:
            # Batch prediction
            return predict_batch(pipeline, threshold, samples)
            
    except Exception as e:
        logger.error(f"Failed to load pipeline: {str(e)}")
        return [{'error': str(e), 'proba': None, 'label': None}]


def get_prediction_summary(predictions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Get summary statistics for batch predictions.
    
    Args:
        predictions: List of prediction results
        
    Returns:
        Summary statistics dictionary
    """
    valid_predictions = [p for p in predictions if 'error' not in p]
    
    if not valid_predictions:
        return {
            'total_predictions': len(predictions),
            'valid_predictions': 0,
            'errors': len(predictions),
            'avg_probability': None,
            'class_distribution': None
        }
    
    probabilities = [p['proba'] for p in valid_predictions]
    labels = [p['label'] for p in valid_predictions]
    
    summary = {
        'total_predictions': len(predictions),
        'valid_predictions': len(valid_predictions),
        'errors': len(predictions) - len(valid_predictions),
        'avg_probability': float(np.mean(probabilities)),
        'class_distribution': {
            'class_0': int(sum(1 for l in labels if l == 0)),
            'class_1': int(sum(1 for l in labels if l == 1))
        }
    }
    
    return summary
