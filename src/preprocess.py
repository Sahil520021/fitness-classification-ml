"""
Data preprocessing and feature engineering for the fitness classification project.
"""
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.base import BaseEstimator, TransformerMixin
from typing import List, Tuple
import logging

from .config import NUMERICAL_FEATURES, CATEGORICAL_FEATURES

logger = logging.getLogger(__name__)


class OutlierIndicator(BaseEstimator, TransformerMixin):
    """Create outlier indicator features using robust statistics."""
    
    def __init__(self, method='iqr', threshold=1.5):
        self.method = method
        self.threshold = threshold
        self.outlier_cols_ = []
        
    def fit(self, X, y=None):
        """Fit the outlier detector."""
        if isinstance(X, pd.DataFrame):
            X = X.values
        self.outlier_cols_ = []
        
        for i, col in enumerate(X.T):
            if self.method == 'iqr':
                Q1, Q3 = np.percentile(col, [25, 75])
                IQR = Q3 - Q1
                lower_bound = Q1 - self.threshold * IQR
                upper_bound = Q3 + self.threshold * IQR
            elif self.method == 'zscore':
                median = np.median(col)
                mad = np.median(np.abs(col - median))
                lower_bound = median - self.threshold * mad
                upper_bound = median + self.threshold * mad
            else:
                raise ValueError(f"Unknown method: {self.method}")
                
            self.outlier_cols_.append((lower_bound, upper_bound))
        
        return self
    
    def transform(self, X):
        """Transform data to include outlier indicators."""
        if isinstance(X, pd.DataFrame):
            X = X.values
            
        outlier_indicators = np.zeros((X.shape[0], X.shape[1]))
        
        for i, (col, (lower, upper)) in enumerate(zip(X.T, self.outlier_cols_)):
            outlier_indicators[:, i] = ((col < lower) | (col > upper)).astype(int)
        
        # Combine original features with outlier indicators
        result = np.column_stack([X, outlier_indicators])
        
        return result


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Engineer new features from existing ones."""
    
    def fit(self, X, y=None):
        """Fit the feature engineer (no-op)."""
        return self
    
    def transform(self, X):
        """Transform data to include engineered features."""
        if isinstance(X, pd.DataFrame):
            X = X.copy()
        else:
            X = pd.DataFrame(X, columns=NUMERICAL_FEATURES)
        
        # BMI calculation
        if 'weight_kg' in X.columns and 'height_cm' in X.columns:
            X['bmi'] = X['weight_kg'] / ((X['height_cm'] / 100) ** 2)
        
        # Pulse pressure proxy
        if 'blood_pressure' in X.columns and 'heart_rate' in X.columns:
            X['pulse_pressure_proxy'] = X['blood_pressure'] - X['heart_rate']
        
        # Age groups
        if 'age' in X.columns:
            X['age_group'] = pd.cut(X['age'], bins=[0, 30, 50, 70, 100], 
                                   labels=['young', 'adult', 'senior', 'elderly'])
        
        return X


class Winsorizer(BaseEstimator, TransformerMixin):
    """Winsorize numerical features to handle outliers."""
    
    def __init__(self, limits=(0.01, 0.01)):
        self.limits = limits
        
    def fit(self, X, y=None):
        """Fit the winsorizer (no-op)."""
        return self
    
    def transform(self, X):
        """Transform data by winsorizing outliers."""
        if isinstance(X, pd.DataFrame):
            X = X.copy()
        else:
            X = pd.DataFrame(X, columns=NUMERICAL_FEATURES)
        
        for col in NUMERICAL_FEATURES:
            if col in X.columns:
                lower = np.percentile(X[col].dropna(), self.limits[0] * 100)
                upper = np.percentile(X[col].dropna(), (1 - self.limits[1]) * 100)
                X[col] = X[col].clip(lower=lower, upper=upper)
        
        return X


def normalize_smokes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize the smokes column to binary values.
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with normalized smokes column
    """
    if 'smokes' not in df.columns:
        return df
    
    df = df.copy()
    
    # Define mapping for smoking status
    smoking_mapping = {
        'yes': 1, '1': 1, 1: 1, 'true': 1, 'True': 1,
        'no': 0, '0': 0, 0: 0, 'false': 0, 'False': 0
    }
    
    # Apply mapping and handle invalid values
    df['smokes'] = df['smokes'].map(smoking_mapping)
    
    # Convert invalid values to NaN
    df['smokes'] = pd.to_numeric(df['smokes'], errors='coerce')
    
    logger.info(f"Normalized smokes column. Unique values: {df['smokes'].unique()}")
    
    return df


def build_preprocessor() -> Tuple[ColumnTransformer, List[str]]:
    """
    Build the preprocessing pipeline using ColumnTransformer.
    
    Returns:
        Tuple of (fitted preprocessor, feature names after transformation)
    """
    logger.info("Building preprocessing pipeline")
    
    # Numerical features pipeline (only pure numerical features)
    numerical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('winsorizer', Winsorizer(limits=(0.01, 0.01))),
        ('scaler', StandardScaler())
    ])
    
    # Categorical features pipeline (including engineered categorical features)
    categorical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(drop='if_binary', sparse_output=False))
    ])
    
    # Combine pipelines
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_pipeline, NUMERICAL_FEATURES),
            ('cat', categorical_pipeline, CATEGORICAL_FEATURES)
        ],
        remainder='drop'
    )
    
    logger.info("Preprocessing pipeline built successfully")
    
    return preprocessor


def preprocess_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Preprocess data including feature engineering before splitting into numerical/categorical.
    
    Args:
        df: Input DataFrame
        
    Returns:
        Tuple of (preprocessed DataFrame, list of feature names)
    """
    logger.info("Preprocessing data with feature engineering")
    
    df = df.copy()
    
    # Apply feature engineering first
    feature_engineer = FeatureEngineer()
    df = feature_engineer.transform(df)
    
    # Get the updated feature lists
    numerical_features = NUMERICAL_FEATURES + ['bmi', 'pulse_pressure_proxy']
    categorical_features = CATEGORICAL_FEATURES + ['age_group']
    
    # Ensure all features exist
    available_numerical = [col for col in numerical_features if col in df.columns]
    available_categorical = [col for col in categorical_features if col in df.columns]
    
    logger.info(f"Available numerical features: {available_numerical}")
    logger.info(f"Available categorical features: {available_categorical}")
    
    return df, available_numerical, available_categorical


def get_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    """
    Get feature names after preprocessing transformation.
    
    Args:
        preprocessor: Fitted ColumnTransformer
        
    Returns:
        List of feature names
    """
    try:
        return preprocessor.get_feature_names_out().tolist()
    except AttributeError:
        # Fallback for older scikit-learn versions
        feature_names = []
        
        # Numerical features
        num_features = NUMERICAL_FEATURES + ['bmi', 'pulse_pressure_proxy', 'age_group']
        feature_names.extend(num_features)
        
        # Categorical features (after one-hot encoding)
        for feature in CATEGORICAL_FEATURES:
            if feature == 'gender':
                feature_names.append('gender_M')  # Assuming binary encoding
            elif feature == 'smokes':
                feature_names.append('smokes')
        
        return feature_names
