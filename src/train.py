#!/usr/bin/env python3
"""
Main training script for the fitness classification project.
"""
import argparse
import json
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, f1_score, balanced_accuracy_score, average_precision_score, brier_score_loss
import warnings
warnings.filterwarnings('ignore')

from .data import load_csv, split_data, get_data_info
from .preprocess import normalize_smokes, build_preprocessor
from .modeling import train_models, tune_threshold, calibrate_model, save_models, get_feature_importance
from .config import TARGET, NUMERICAL_FEATURES, CATEGORICAL_FEATURES, PERFORMANCE_THRESHOLDS

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train fitness classification model')
    parser.add_argument('--data_path', type=str, required=True, help='Path to fitness dataset CSV')
    parser.add_argument('--out_dir', type=str, default='artifacts', help='Output directory for artifacts')
    
    args = parser.parse_args()
    
    # Create output directory
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info("Starting fitness classification model training")
    logger.info(f"Data path: {args.data_path}")
    logger.info(f"Output directory: {out_dir}")
    
    try:
        # Load and preprocess data
        logger.info("Loading and preprocessing data...")
        df = load_csv(args.data_path)
        
        # Normalize smokes column
        df = normalize_smokes(df)
        
        # Get data info
        data_info = get_data_info(df)
        logger.info(f"Dataset shape: {data_info['shape']}")
        logger.info(f"Missing values: {data_info['missing_percentage']}")
        logger.info(f"Target distribution: {data_info['target_distribution']}")
        
        # Split data
        train_df, val_df, test_df = split_data(df)
        
        # Build and fit preprocessor
        logger.info("Building preprocessing pipeline...")
        
        # Preprocess data with feature engineering first
        from .preprocess import preprocess_data
        train_df_processed, numerical_features, categorical_features = preprocess_data(train_df)
        val_df_processed, _, _ = preprocess_data(val_df)
        test_df_processed, _, _ = preprocess_data(test_df)
        
        # Build preprocessor with updated feature lists
        preprocessor = build_preprocessor()
        
        # Create a new ColumnTransformer with the updated feature lists
        from sklearn.compose import ColumnTransformer
        from sklearn.pipeline import Pipeline
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler, OneHotEncoder
        
        # Numerical features pipeline
        numerical_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        # Categorical features pipeline
        categorical_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(drop='if_binary', sparse_output=False))
        ])
        
        # Create new preprocessor with correct feature lists
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numerical_pipeline, numerical_features),
                ('cat', categorical_pipeline, categorical_features)
            ],
            remainder='drop'
        )
        
        # Fit preprocessor
        preprocessor.fit(train_df_processed)
        
        # Transform data
        X_train_transformed = preprocessor.transform(train_df_processed)
        X_val_transformed = preprocessor.transform(val_df_processed)
        X_test_transformed = preprocessor.transform(test_df_processed)
        
        # Get feature names
        try:
            feature_names = preprocessor.get_feature_names_out().tolist()
        except AttributeError:
            # Fallback for older scikit-learn versions
            feature_names = [f"feature_{i}" for i in range(X_train_transformed.shape[1])]
        
        logger.info(f"Transformed features shape: {X_train_transformed.shape}")
        logger.info(f"Feature names: {feature_names[:5]}... (showing first 5)")
        
        # Prepare target variables
        y_train = train_df[TARGET].values
        y_val = val_df[TARGET].values
        y_test = test_df[TARGET].values
        
        # Train models
        logger.info("Training models...")
        model_results = train_models(X_train_transformed, y_train, X_val_transformed, y_val)
        
        best_model = model_results['best_model']
        best_model_name = model_results['best_model_name']
        best_score = model_results['best_score']
        
        # Threshold tuning
        logger.info("Tuning classification threshold...")
        y_val_proba = best_model.predict_proba(X_val_transformed)[:, 1]
        best_threshold, threshold_metrics = tune_threshold(y_val, y_val_proba)
        
        # Model calibration
        logger.info("Calibrating model...")
        calibrated_model = calibrate_model(best_model, X_train_transformed, y_train, X_val_transformed, y_val)
        
        # Create final pipeline with feature engineering included
        from sklearn.pipeline import Pipeline
        from .preprocess import FeatureEngineer
        
        # Create feature engineering step
        feature_engineer = FeatureEngineer()
        
        # Create final pipeline that includes feature engineering
        pipeline = Pipeline([
            ('feature_engineer', feature_engineer),
            ('preprocessor', preprocessor),
            ('classifier', calibrated_model)
        ])
        
        # Evaluate on test set (now using raw test data since pipeline handles preprocessing)
        logger.info("Evaluating on test set...")
        y_test_proba = pipeline.predict_proba(test_df)[:, 1]
        y_test_pred = (y_test_proba >= best_threshold).astype(int)
        
        # Calculate test metrics
        test_metrics = {
            'roc_auc': roc_auc_score(y_test, y_test_proba),
            'f1_macro': f1_score(y_test, y_test_pred, average='macro'),
            'balanced_accuracy': balanced_accuracy_score(y_test, y_test_pred),
            'pr_auc': average_precision_score(y_test, y_test_proba),
            'brier_score': brier_score_loss(y_test, y_test_proba),
            'best_threshold': best_threshold
        }
        
        # Generate classification report and confusion matrix
        test_report = classification_report(y_test, y_test_pred, output_dict=True)
        test_confusion_matrix = confusion_matrix(y_test, y_test_pred).tolist()
        
        # Calculate prevalence
        prevalence = np.mean(y_test)
        
        # Compile all metrics
        all_metrics = {
            'model_info': {
                'best_model': best_model_name,
                'best_cv_score': best_score,
                'best_threshold': best_threshold
            },
            'validation_metrics': threshold_metrics,
            'test_metrics': test_metrics,
            'classification_report': test_report,
            'confusion_matrix': test_confusion_matrix,
            'prevalence': float(prevalence),
            'data_info': {
                'train_samples': len(train_df),
                'val_samples': len(val_df),
                'test_samples': len(test_df),
                'total_features': len(feature_names)
            }
        }
        
        # Save metrics
        metrics_path = out_dir / "metrics.json"
        with open(metrics_path, 'w') as f:
            json.dump(all_metrics, f, indent=2, default=str)
        
        # Save models
        save_models(preprocessor, calibrated_model, pipeline, out_dir)
        
        # Feature importance analysis
        logger.info("Analyzing feature importance...")
        feature_importance = get_feature_importance(calibrated_model, feature_names)
        
        if not feature_importance.empty:
            importance_path = out_dir / "feature_importance.csv"
            feature_importance.to_csv(importance_path, index=False)
            logger.info(f"Feature importance saved to {importance_path}")
            
            # Log top features
            top_features = feature_importance.head(10)
            logger.info("Top 10 most important features:")
            for _, row in top_features.iterrows():
                logger.info(f"  {row['feature']}: {row['importance']:.4f}")
        
        # Performance assessment
        roc_auc = test_metrics['roc_auc']
        if roc_auc >= PERFORMANCE_THRESHOLDS['excellent']:
            performance_level = "EXCELLENT"
        elif roc_auc >= PERFORMANCE_THRESHOLDS['good']:
            performance_level = "GOOD"
        elif roc_auc >= PERFORMANCE_THRESHOLDS['baseline']:
            performance_level = "BASELINE"
        else:
            performance_level = "BELOW_BASELINE"
        
        # Final summary
        logger.info("=" * 60)
        logger.info("TRAINING COMPLETED SUCCESSFULLY")
        logger.info("=" * 60)
        logger.info(f"Best model: {best_model_name}")
        logger.info(f"ROC-AUC: {roc_auc:.4f} ({performance_level})")
        logger.info(f"F1 Score: {test_metrics['f1_macro']:.4f}")
        logger.info(f"Balanced Accuracy: {test_metrics['balanced_accuracy']:.4f}")
        logger.info(f"Best threshold: {best_threshold:.3f}")
        logger.info(f"Prevalence: {prevalence:.3f}")
        logger.info(f"Models saved to: {out_dir}")
        logger.info("=" * 60)
        
        # Performance recommendations
        if roc_auc < PERFORMANCE_THRESHOLDS['good']:
            logger.warning("Performance below target. Consider:")
            logger.warning("- Feature engineering")
            logger.warning("- Collecting more data")
            logger.warning("- Trying different algorithms")
            logger.warning("- Hyperparameter tuning")
        
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise


if __name__ == "__main__":
    main()
