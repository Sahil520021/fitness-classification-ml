"""
Model training and selection for the fitness classification project.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, f1_score, balanced_accuracy_score, average_precision_score, brier_score_loss
from sklearn.pipeline import Pipeline
import xgboost as xgb
import lightgbm as lgb
from typing import Dict, Any, Tuple, List
import logging
import joblib
from pathlib import Path

from .config import (
    RANDOM_STATE, CV_FOLDS, THRESHOLD_GRID, 
    LOGISTIC_REGRESSION_PARAMS, RANDOM_FOREST_PARAMS,
    XGBOOST_PARAMS, LIGHTGBM_PARAMS, MODEL_FILES
)

logger = logging.getLogger(__name__)


def get_model_candidates() -> Dict[str, Any]:
    """
    Get model candidates with their parameter grids.
    
    Returns:
        Dictionary mapping model names to (estimator, param_grid) tuples
    """
    models = {}
    
    # Logistic Regression
    models['logistic_regression'] = (
        LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
        LOGISTIC_REGRESSION_PARAMS
    )
    
    # Random Forest
    models['random_forest'] = (
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        RANDOM_FOREST_PARAMS
    )
    
    # XGBoost
    models['xgboost'] = (
        xgb.XGBClassifier(random_state=RANDOM_STATE, eval_metric='logloss', n_jobs=-1),
        XGBOOST_PARAMS
    )
    
    # LightGBM
    models['lightgbm'] = (
        lgb.LGBMClassifier(random_state=RANDOM_STATE, verbose=-1, n_jobs=-1),
        LIGHTGBM_PARAMS
    )
    
    return models


def calculate_scale_pos_weight(y: np.ndarray) -> float:
    """
    Calculate scale_pos_weight for imbalanced datasets.
    
    Args:
        y: Target array
        
    Returns:
        Scale positive weight value
    """
    neg_count = np.sum(y == 0)
    pos_count = np.sum(y == 1)
    return neg_count / pos_count if pos_count > 0 else 1.0


def train_models(X_train: np.ndarray, y_train: np.ndarray, 
                 X_val: np.ndarray, y_val: np.ndarray) -> Dict[str, Any]:
    """
    Train and evaluate multiple models using cross-validation.
    
    Args:
        X_train: Training features
        y_train: Training targets
        X_val: Validation features
        y_val: Validation targets
        
    Returns:
        Dictionary with model results and best model
    """
    logger.info("Starting model training and selection")
    
    # Calculate scale_pos_weight for XGBoost
    scale_pos_weight = calculate_scale_pos_weight(y_train)
    logger.info(f"Scale positive weight: {scale_pos_weight:.3f}")
    
    # Get model candidates
    models = get_model_candidates()
    
    # Cross-validation setup
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    
    results = {}
    best_score = 0
    best_model = None
    best_model_name = None
    
    for name, (estimator, param_grid) in models.items():
        logger.info(f"Training {name}...")
        
        # Set scale_pos_weight for XGBoost
        if name == 'xgboost':
            estimator.set_params(scale_pos_weight=scale_pos_weight)
        
        # Grid search with cross-validation
        grid_search = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            cv=cv,
            scoring='roc_auc',
            n_jobs=-1,
            verbose=0
        )
        
        grid_search.fit(X_train, y_train)
        
        # Get best estimator
        best_estimator = grid_search.best_estimator_
        
        # Evaluate on validation set
        y_pred_proba = best_estimator.predict_proba(X_val)[:, 1]
        y_pred = best_estimator.predict(X_val)
        
        # Calculate metrics
        metrics = {
            'roc_auc': roc_auc_score(y_val, y_pred_proba),
            'f1_macro': f1_score(y_val, y_pred, average='macro'),
            'balanced_accuracy': balanced_accuracy_score(y_val, y_pred),
            'pr_auc': average_precision_score(y_val, y_pred_proba),
            'brier_score': brier_score_loss(y_val, y_pred_proba)
        }
        
        results[name] = {
            'estimator': best_estimator,
            'best_params': grid_search.best_params_,
            'cv_score': grid_search.best_score_,
            'val_metrics': metrics
        }
        
        logger.info(f"{name} - ROC-AUC: {metrics['roc_auc']:.4f}, F1: {metrics['f1_macro']:.4f}")
        
        # Track best model
        if metrics['roc_auc'] > best_score:
            best_score = metrics['roc_auc']
            best_model = best_estimator
            best_model_name = name
    
    logger.info(f"Best model: {best_model_name} with ROC-AUC: {best_score:.4f}")
    
    return {
        'results': results,
        'best_model': best_model,
        'best_model_name': best_model_name,
        'best_score': best_score
    }


def tune_threshold(y_val: np.ndarray, y_pred_proba: np.ndarray) -> Tuple[float, Dict[str, float]]:
    """
    Tune classification threshold to optimize F1 score.
    
    Args:
        y_val: Validation targets
        y_pred_proba: Validation probabilities
        
    Returns:
        Tuple of (best_threshold, best_metrics)
    """
    logger.info("Tuning classification threshold")
    
    best_threshold = 0.5
    best_f1 = 0
    best_metrics = {}
    
    for threshold in THRESHOLD_GRID:
        y_pred = (y_pred_proba >= threshold).astype(int)
        
        f1 = f1_score(y_val, y_pred, average='macro')
        bal_acc = balanced_accuracy_score(y_val, y_pred)
        roc_auc = roc_auc_score(y_val, y_pred_proba)
        
        # Prioritize F1, then balanced accuracy, then ROC-AUC
        if (f1 > best_f1 or 
            (f1 == best_f1 and bal_acc > best_metrics.get('balanced_accuracy', 0)) or
            (f1 == best_f1 and bal_acc == best_metrics.get('balanced_accuracy', 0) and roc_auc > best_metrics.get('roc_auc', 0))):
            
            best_threshold = threshold
            best_f1 = f1
            best_metrics = {
                'threshold': threshold,
                'f1_macro': f1,
                'balanced_accuracy': bal_acc,
                'roc_auc': roc_auc
            }
    
    logger.info(f"Best threshold: {best_threshold:.3f} with F1: {best_f1:.4f}")
    
    return best_threshold, best_metrics


def calibrate_model(estimator, X_train: np.ndarray, y_train: np.ndarray,
                   X_val: np.ndarray, y_val: np.ndarray) -> Any:
    """
    Calibrate model probabilities if needed.
    
    Args:
        estimator: Trained estimator
        X_train: Training features
        y_train: Training targets
        X_val: Validation features
        y_val: Validation targets
        
    Returns:
        Calibrated estimator
    """
    logger.info("Checking if model calibration is needed")
    
    # Skip calibration for already calibrated models (like LogisticRegression)
    if hasattr(estimator, 'predict_proba') and not hasattr(estimator, 'calibrated_classifiers_'):
        # For tree-based models, use calibration
        if hasattr(estimator, 'feature_importances_'):
            # Combine train and validation for calibration
            X_cal = np.vstack([X_train, X_val])
            y_cal = np.hstack([y_train, y_val])
            
            # Choose calibration method based on sample size
            method = 'isotonic' if len(X_cal) > 1000 else 'sigmoid'
            
            logger.info(f"Calibrating with {method} method")
            
            calibrated = CalibratedClassifierCV(
                estimator, 
                method=method, 
                cv='prefit'
            )
            calibrated.fit(X_cal, y_cal)
            
            return calibrated
    
    logger.info("No calibration needed")
    return estimator


def save_models(preprocessor, best_model: Any, pipeline: Pipeline, 
                out_dir: Path) -> None:
    """
    Save trained models and pipeline.
    
    Args:
        preprocessor: Fitted preprocessor
        best_model: Best trained model
        pipeline: Complete pipeline
        out_dir: Output directory
    """
    logger.info("Saving models and pipeline")
    
    # Ensure output directory exists
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Save individual components
    joblib.dump(preprocessor, out_dir / "preprocessor.joblib")
    joblib.dump(best_model, out_dir / "best_model.joblib")
    joblib.dump(pipeline, out_dir / "pipeline.joblib")
    
    logger.info("Models saved successfully")


def get_feature_importance(model: Any, feature_names: List[str]) -> pd.DataFrame:
    """
    Extract feature importance from trained model.
    
    Args:
        model: Trained model
        feature_names: List of feature names
        
    Returns:
        DataFrame with feature importance
    """
    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importance = np.abs(model.coef_[0])
    else:
        return pd.DataFrame()
    
    # Handle calibrated models
    if hasattr(model, 'calibrated_classifiers_'):
        base_model = model.calibrated_classifiers_[0].base_estimator
        if hasattr(base_model, 'feature_importances_'):
            importance = base_model.feature_importances_
        elif hasattr(base_model, 'coef_'):
            importance = np.abs(base_model.coef_[0])
    
    return pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    }).sort_values('importance', ascending=False)
