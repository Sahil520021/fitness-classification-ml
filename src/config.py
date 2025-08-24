"""
Configuration constants for the fitness classification project.
"""
import numpy as np
from pathlib import Path

# Random state for reproducibility
RANDOM_STATE = 42

# Data splitting
TEST_SIZE = 0.2
VAL_SIZE = 0.2

# Target column
TARGET = "is_fit"

# Feature columns
NUMERICAL_FEATURES = [
    "age", "height_cm", "weight_kg", "heart_rate", 
    "blood_pressure", "sleep_hours", "nutrition_quality", "activity_index"
]

CATEGORICAL_FEATURES = ["smokes", "gender"]

# Threshold tuning grid for binary classification
THRESHOLD_GRID = np.arange(0.3, 0.71, 0.01)

# Model hyperparameter search spaces
LOGISTIC_REGRESSION_PARAMS = {
    'C': [0.01, 0.1, 1, 10],
    'class_weight': ['balanced', None]
}

RANDOM_FOREST_PARAMS = {
    'n_estimators': [200, 500],
    'max_depth': [None, 6, 10],
    'min_samples_leaf': [1, 3, 5]
}

XGBOOST_PARAMS = {
    'max_depth': [3, 5],
    'learning_rate': [0.03, 0.1],
    'n_estimators': [300, 600],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0]
}

LIGHTGBM_PARAMS = {
    'num_leaves': [31, 63],
    'learning_rate': [0.03, 0.1],
    'n_estimators': [300, 600],
    'class_weight': ['balanced', None]
}

# Cross-validation
CV_FOLDS = 5

# SHAP analysis
SHAP_SAMPLE_SIZE = 500

# File paths
ARTIFACTS_DIR = Path("artifacts")
MODEL_FILES = {
    "preprocessor": ARTIFACTS_DIR / "preprocessor.joblib",
    "best_model": ARTIFACTS_DIR / "best_model.joblib",
    "pipeline": ARTIFACTS_DIR / "pipeline.joblib",
    "metrics": ARTIFACTS_DIR / "metrics.json"
}

# Performance thresholds
PERFORMANCE_THRESHOLDS = {
    "baseline": 0.60,
    "good": 0.75,
    "excellent": 0.85
}
