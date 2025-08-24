#!/usr/bin/env python3
"""
Model evaluation script for the fitness classification project.
"""
import argparse
import json
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix
import joblib
import warnings
warnings.filterwarnings('ignore')

from .data import load_csv, split_data
from .preprocess import normalize_smokes
from .config import TARGET, NUMERICAL_FEATURES, CATEGORICAL_FEATURES

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_trained_pipeline(artifacts_dir: Path):
    """
    Load the trained pipeline and metrics.
    
    Args:
        artifacts_dir: Path to artifacts directory
        
    Returns:
        Tuple of (pipeline, metrics, threshold)
    """
    pipeline_path = artifacts_dir / "pipeline.joblib"
    metrics_path = artifacts_dir / "metrics.json"
    
    if not pipeline_path.exists():
        raise FileNotFoundError(f"Pipeline not found at {pipeline_path}")
    if not metrics_path.exists():
        raise FileNotFoundError(f"Metrics not found at {metrics_path}")
    
    # Load pipeline and metrics
    pipeline = joblib.load(pipeline_path)
    with open(metrics_path, 'r') as f:
        metrics = json.load(f)
    
    threshold = metrics.get('test_metrics', {}).get('best_threshold', 0.5)
    
    logger.info(f"Loaded pipeline from {pipeline_path}")
    logger.info(f"Best threshold: {threshold}")
    
    return pipeline, metrics, threshold


def plot_roc_curve(y_true: np.ndarray, y_proba: np.ndarray, 
                   save_path: Path, title: str = "ROC Curve"):
    """
    Plot ROC curve and save to file.
    
    Args:
        y_true: True labels
        y_proba: Predicted probabilities
        save_path: Path to save the plot
        title: Plot title
    """
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = np.trapz(tpr, fpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"ROC curve saved to {save_path}")


def plot_pr_curve(y_true: np.ndarray, y_proba: np.ndarray, 
                  save_path: Path, title: str = "Precision-Recall Curve"):
    """
    Plot Precision-Recall curve and save to file.
    
    Args:
        y_true: True labels
        y_proba: Predicted probabilities
        save_path: Path to save the plot
        title: Plot title
    """
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    pr_auc = np.trapz(precision, recall)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='blue', lw=2, label=f'PR curve (AUC = {pr_auc:.3f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(title)
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Precision-Recall curve saved to {save_path}")


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, 
                         save_path: Path, title: str = "Confusion Matrix"):
    """
    Plot confusion matrix and save to file.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        save_path: Path to save the plot
        title: Plot title
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(title)
    plt.colorbar()
    
    # Add text annotations
    thresh = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Confusion matrix saved to {save_path}")


def print_metrics_table(metrics: dict):
    """
    Print a concise table of metrics.
    
    Args:
        metrics: Dictionary containing metrics
    """
    test_metrics = metrics.get('test_metrics', {})
    
    print("\n" + "="*60)
    print("MODEL PERFORMANCE SUMMARY")
    print("="*60)
    print(f"{'Metric':<25} {'Value':<15} {'Status':<20}")
    print("-"*60)
    
    # ROC-AUC
    roc_auc = test_metrics.get('roc_auc', 0)
    if roc_auc >= 0.85:
        status = "EXCELLENT"
    elif roc_auc >= 0.75:
        status = "GOOD"
    elif roc_auc >= 0.60:
        status = "BASELINE"
    else:
        status = "BELOW_BASELINE"
    print(f"{'ROC-AUC':<25} {roc_auc:<15.4f} {status:<20}")
    
    # F1 Score
    f1 = test_metrics.get('f1_macro', 0)
    print(f"{'F1 Score (Macro)':<25} {f1:<15.4f} {'':<20}")
    
    # Balanced Accuracy
    bal_acc = test_metrics.get('balanced_accuracy', 0)
    print(f"{'Balanced Accuracy':<25} {bal_acc:<15.4f} {'':<20}")
    
    # PR-AUC
    pr_auc = test_metrics.get('pr_auc', 0)
    print(f"{'PR-AUC':<25} {pr_auc:<15.4f} {'':<20}")
    
    # Brier Score
    brier = test_metrics.get('brier_score', 0)
    print(f"{'Brier Score':<25} {brier:<15.4f} {'':<20}")
    
    # Best Threshold
    threshold = test_metrics.get('best_threshold', 0.5)
    print(f"{'Best Threshold':<25} {threshold:<15.3f} {'':<20}")
    
    print("-"*60)
    
    # Model info
    model_info = metrics.get('model_info', {})
    print(f"Best Model: {model_info.get('best_model', 'Unknown')}")
    print(f"CV Score: {model_info.get('best_cv_score', 0):.4f}")
    
    # Data info
    data_info = metrics.get('data_info', {})
    print(f"Test Samples: {data_info.get('test_samples', 0)}")
    print(f"Total Features: {data_info.get('total_features', 0)}")
    
    print("="*60)


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description='Evaluate trained fitness classification model')
    parser.add_argument('--data_path', type=str, required=True, help='Path to fitness dataset CSV')
    parser.add_argument('--artifacts_dir', type=str, default='artifacts', help='Path to artifacts directory')
    
    args = parser.parse_args()
    
    artifacts_dir = Path(args.artifacts_dir)
    
    logger.info("Starting model evaluation")
    logger.info(f"Data path: {args.data_path}")
    logger.info(f"Artifacts directory: {artifacts_dir}")
    
    try:
        # Load trained pipeline and metrics
        pipeline, metrics, threshold = load_trained_pipeline(artifacts_dir)
        
        # Load and preprocess test data
        logger.info("Loading test data...")
        df = load_csv(args.data_path)
        df = normalize_smokes(df)
        
        # Split data to get test set
        _, _, test_df = split_data(df)
        
        # Apply the same preprocessing with feature engineering
        from .preprocess import preprocess_data
        test_df_processed, numerical_features, categorical_features = preprocess_data(test_df)
        
        # Prepare features and target
        X_test = test_df_processed[numerical_features + categorical_features]
        y_test = test_df[TARGET].values
        
        # Make predictions
        logger.info("Making predictions...")
        y_test_proba = pipeline.predict_proba(X_test)[:, 1]
        y_test_pred = (y_test_proba >= threshold).astype(int)
        
        # Calculate metrics
        logger.info("Calculating metrics...")
        from sklearn.metrics import roc_auc_score, f1_score, balanced_accuracy_score, average_precision_score, brier_score_loss
        
        test_metrics = {
            'roc_auc': roc_auc_score(y_test, y_test_proba),
            'f1_macro': f1_score(y_test, y_test_pred, average='macro'),
            'balanced_accuracy': balanced_accuracy_score(y_test, y_test_pred),
            'pr_auc': average_precision_score(y_test, y_test_proba),
            'brier_score': brier_score_loss(y_test, y_test_proba),
            'best_threshold': threshold
        }
        
        # Update metrics with calculated values
        metrics['test_metrics'] = test_metrics
        
        # Save updated metrics
        metrics_path = artifacts_dir / "metrics.json"
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2, default=str)
        
        # Generate plots
        logger.info("Generating evaluation plots...")
        
        # ROC curve
        roc_path = artifacts_dir / "roc_curve.png"
        plot_roc_curve(y_test, y_test_proba, roc_path)
        
        # Precision-Recall curve
        pr_path = artifacts_dir / "pr_curve.png"
        plot_pr_curve(y_test, y_test_proba, pr_path)
        
        # Confusion matrix
        cm_path = artifacts_dir / "confusion_matrix.png"
        plot_confusion_matrix(y_test, y_test_pred, cm_path)
        
        # Print metrics table
        print_metrics_table(metrics)
        
        logger.info("Evaluation completed successfully")
        logger.info(f"Plots saved to: {artifacts_dir}")
        
    except Exception as e:
        logger.error(f"Evaluation failed: {str(e)}")
        raise


if __name__ == "__main__":
    main()
