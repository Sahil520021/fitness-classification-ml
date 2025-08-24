"""
Data loading and splitting utilities for the fitness classification project.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from typing import Tuple, Dict, Any
import logging

from .config import RANDOM_STATE, TEST_SIZE, VAL_SIZE, TARGET

logger = logging.getLogger(__name__)


def load_csv(path: str) -> pd.DataFrame:
    """
    Load CSV file with proper data type handling.
    
    Args:
        path: Path to the CSV file
        
    Returns:
        Loaded DataFrame with coerced data types
    """
    logger.info(f"Loading data from {path}")
    
    # Load with dtypes="ignore" to avoid type inference issues
    df = pd.read_csv(path, dtype=str)
    
    # Coerce numerical columns to appropriate types
    numerical_cols = ['age', 'height_cm', 'weight_kg', 'heart_rate', 
                     'blood_pressure', 'sleep_hours', 'nutrition_quality', 'activity_index']
    
    for col in numerical_cols:
        if col in df.columns:
            # Handle mixed types and convert to numeric
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Convert target to int
    if TARGET in df.columns:
        df[TARGET] = pd.to_numeric(df[TARGET], errors='coerce').astype('Int64')
    
    logger.info(f"Loaded {len(df)} rows and {len(df.columns)} columns")
    logger.info(f"Data types: {df.dtypes.to_dict()}")
    
    return df


def split_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split data into train, validation, and test sets using stratification.
    
    Args:
        df: Input DataFrame
        
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    logger.info("Splitting data into train/validation/test sets")
    
    # First, hold out test set (20%)
    train_val_df, test_df = train_test_split(
        df, 
        test_size=TEST_SIZE, 
        random_state=RANDOM_STATE,
        stratify=df[TARGET] if TARGET in df.columns else None
    )
    
    # Then split remaining data into train and validation (20% of remaining)
    val_ratio = VAL_SIZE / (1 - TEST_SIZE)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_ratio,
        random_state=RANDOM_STATE,
        stratify=train_val_df[TARGET] if TARGET in train_val_df.columns else None
    )
    
    logger.info(f"Train set: {len(train_df)} samples")
    logger.info(f"Validation set: {len(val_df)} samples") 
    logger.info(f"Test set: {len(test_df)} samples")
    
    # Log class distribution
    if TARGET in df.columns:
        for name, data in [("Train", train_df), ("Validation", val_df), ("Test", test_df)]:
            class_counts = data[TARGET].value_counts().sort_index()
            logger.info(f"{name} class distribution: {class_counts.to_dict()}")
    
    return train_df, val_df, test_df


def get_data_info(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Get basic information about the dataset.
    
    Args:
        df: Input DataFrame
        
    Returns:
        Dictionary with dataset information
    """
    info = {
        "shape": df.shape,
        "dtypes": df.dtypes.to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "missing_percentage": (df.isnull().sum() / len(df) * 100).to_dict()
    }
    
    if TARGET in df.columns:
        info["target_distribution"] = df[TARGET].value_counts().sort_index().to_dict()
        info["target_balance"] = len(df[df[TARGET] == 1]) / len(df)
    
    return info
