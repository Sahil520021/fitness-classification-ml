"""
Utility functions for the fitness classification project.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import logging
import shap
from typing import List, Dict, Any, Tuple
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


def setup_plotting_style():
    """Set up consistent plotting style for all visualizations."""
    plt.style.use('default')
    sns.set_palette("husl")
    plt.rcParams['figure.figsize'] = (10, 6)
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.titlesize'] = 12
    plt.rcParams['axes.labelsize'] = 10
    plt.rcParams['xtick.labelsize'] = 9
    plt.rcParams['ytick.labelsize'] = 9


def create_correlation_heatmap(df: pd.DataFrame, save_path: Path, 
                              title: str = "Feature Correlation Heatmap"):
    """
    Create and save correlation heatmap for numerical features.
    
    Args:
        df: Input DataFrame
        save_path: Path to save the plot
        title: Plot title
    """
    setup_plotting_style()
    
    # Select numerical columns
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    correlation_matrix = df[numerical_cols].corr()
    
    plt.figure(figsize=(12, 10))
    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
    
    sns.heatmap(correlation_matrix, 
                mask=mask,
                annot=True, 
                cmap='coolwarm', 
                center=0,
                square=True,
                fmt='.2f',
                cbar_kws={"shrink": .8})
    
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Correlation heatmap saved to {save_path}")


def create_target_vs_features_plots(df: pd.DataFrame, save_dir: Path, 
                                   target_col: str = "is_fit"):
    """
    Create violin plots for target vs numerical features.
    
    Args:
        df: Input DataFrame
        save_dir: Directory to save plots
        target_col: Target column name
    """
    setup_plotting_style()
    
    # Select numerical features (excluding target)
    numerical_features = df.select_dtypes(include=[np.number]).columns
    numerical_features = [col for col in numerical_features if col != target_col]
    
    # Create subplots
    n_features = len(numerical_features)
    n_cols = 3
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    
    for i, feature in enumerate(numerical_features):
        row = i // n_cols
        col = i % n_cols
        
        ax = axes[row, col]
        
        # Create violin plot
        sns.violinplot(data=df, x=target_col, y=feature, ax=ax)
        ax.set_title(f'{feature} vs {target_col}')
        ax.set_xlabel(target_col)
        ax.set_ylabel(feature)
    
    # Hide empty subplots
    for i in range(n_features, n_rows * n_cols):
        row = i // n_cols
        col = i % n_cols
        axes[row, col].set_visible(False)
    
    plt.tight_layout()
    save_path = save_dir / "target_vs_features.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Target vs features plots saved to {save_path}")


def create_outlier_visualization(df: pd.DataFrame, save_dir: Path, 
                                feature: str = "weight_kg"):
    """
    Create outlier visualization for a specific feature.
    
    Args:
        df: Input DataFrame
        save_dir: Directory to save plots
        feature: Feature to analyze for outliers
    """
    setup_plotting_style()
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Box plot
    axes[0, 0].boxplot(df[feature].dropna())
    axes[0, 0].set_title(f'Box Plot - {feature}')
    axes[0, 0].set_ylabel(feature)
    
    # Histogram
    axes[0, 1].hist(df[feature].dropna(), bins=30, alpha=0.7, edgecolor='black')
    axes[0, 1].set_title(f'Histogram - {feature}')
    axes[0, 1].set_xlabel(feature)
    axes[0, 1].set_ylabel('Frequency')
    
    # Q-Q plot
    from scipy import stats
    stats.probplot(df[feature].dropna(), dist="norm", plot=axes[1, 0])
    axes[1, 0].set_title(f'Q-Q Plot - {feature}')
    
    # Scatter plot with outliers highlighted
    Q1 = df[feature].quantile(0.25)
    Q3 = df[feature].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers = df[(df[feature] < lower_bound) | (df[feature] > upper_bound)]
    normal = df[(df[feature] >= lower_bound) & (df[feature] <= upper_bound)]
    
    axes[1, 1].scatter(normal.index, normal[feature], alpha=0.6, label='Normal', s=20)
    axes[1, 1].scatter(outliers.index, outliers[feature], color='red', alpha=0.8, label='Outliers', s=30)
    axes[1, 1].set_title(f'Outlier Detection - {feature}')
    axes[1, 1].set_xlabel('Index')
    axes[1, 1].set_ylabel(feature)
    axes[1, 1].legend()
    
    plt.tight_layout()
    save_path = save_dir / f"outlier_analysis_{feature}.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Outlier analysis for {feature} saved to {save_path}")


def create_missing_values_plot(df: pd.DataFrame, save_path: Path, 
                              title: str = "Missing Values Analysis"):
    """
    Create missing values visualization.
    
    Args:
        df: Input DataFrame
        save_path: Path to save the plot
        title: Plot title
    """
    setup_plotting_style()
    
    # Calculate missing values
    missing_counts = df.isnull().sum()
    missing_percentages = (missing_counts / len(df)) * 100
    
    # Create subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Bar plot of missing counts
    missing_counts.plot(kind='bar', ax=ax1, color='skyblue', edgecolor='black')
    ax1.set_title('Missing Values Count')
    ax1.set_xlabel('Features')
    ax1.set_ylabel('Count')
    ax1.tick_params(axis='x', rotation=45)
    
    # Bar plot of missing percentages
    missing_percentages.plot(kind='bar', ax=ax2, color='lightcoral', edgecolor='black')
    ax2.set_title('Missing Values Percentage')
    ax2.set_xlabel('Features')
    ax2.set_ylabel('Percentage (%)')
    ax2.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Missing values plot saved to {save_path}")


def create_shap_analysis(pipeline, X_sample: np.ndarray, feature_names: List[str], 
                        save_dir: Path, sample_size: int = 500):
    """
    Create SHAP analysis plots.
    
    Args:
        pipeline: Trained pipeline
        X_sample: Sample of features for SHAP analysis
        feature_names: List of feature names
        save_dir: Directory to save plots
        sample_size: Number of samples to use for SHAP analysis
    """
    try:
        logger.info("Creating SHAP analysis...")
        
        # Sample data if too large
        if len(X_sample) > sample_size:
            indices = np.random.choice(len(X_sample), sample_size, replace=False)
            X_shap = X_sample[indices]
        else:
            X_shap = X_sample
        
        # Get the classifier from pipeline
        classifier = pipeline.named_steps['classifier']
        
        # Create SHAP explainer
        if hasattr(classifier, 'feature_importances_'):
            # Tree-based model
            explainer = shap.TreeExplainer(classifier)
        else:
            # Linear model or other
            explainer = shap.KernelExplainer(classifier.predict_proba, X_shap[:100])
        
        # Calculate SHAP values
        if hasattr(classifier, 'feature_importances_'):
            shap_values = explainer.shap_values(X_shap)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # For binary classification, use positive class
        else:
            shap_values = explainer.shap_values(X_shap)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
        
        # Summary plot
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_shap, feature_names=feature_names, show=False)
        save_path = save_dir / "shap_summary.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        # Bar plot of mean absolute SHAP values
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_shap, feature_names=feature_names, 
                         plot_type="bar", show=False)
        save_path = save_dir / "shap_bar.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"SHAP analysis plots saved to {save_dir}")
        
    except Exception as e:
        logger.warning(f"SHAP analysis failed: {str(e)}")


def create_feature_importance_plot(feature_importance: pd.DataFrame, save_path: Path, 
                                  title: str = "Feature Importance", top_n: int = 20):
    """
    Create feature importance plot.
    
    Args:
        feature_importance: DataFrame with feature importance
        save_path: Path to save the plot
        title: Plot title
        top_n: Number of top features to show
    """
    if feature_importance.empty:
        logger.warning("Feature importance data is empty")
        return
    
    setup_plotting_style()
    
    # Get top N features
    top_features = feature_importance.head(top_n)
    
    plt.figure(figsize=(12, 8))
    bars = plt.barh(range(len(top_features)), top_features['importance'])
    plt.yticks(range(len(top_features)), top_features['feature'])
    plt.xlabel('Importance')
    plt.title(title)
    
    # Add value labels on bars
    for i, bar in enumerate(bars):
        width = bar.get_width()
        plt.text(width + 0.001, bar.get_y() + bar.get_height()/2, 
                f'{width:.4f}', ha='left', va='center')
    
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Feature importance plot saved to {save_path}")


def create_class_distribution_plot(df: pd.DataFrame, target_col: str, save_path: Path,
                                 title: str = "Class Distribution"):
    """
    Create class distribution visualization.
    
    Args:
        df: Input DataFrame
        target_col: Target column name
        save_path: Path to save the plot
        title: Plot title
    """
    setup_plotting_style()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Count plot
    sns.countplot(data=df, x=target_col, ax=ax1, palette='Set2')
    ax1.set_title('Class Counts')
    ax1.set_xlabel('Class')
    ax1.set_ylabel('Count')
    
    # Add count labels on bars
    for p in ax1.patches:
        ax1.annotate(f'{int(p.get_height())}', 
                     (p.get_x() + p.get_width()/2., p.get_height()),
                     ha='center', va='bottom')
    
    # Pie chart
    class_counts = df[target_col].value_counts()
    ax2.pie(class_counts.values, labels=class_counts.index, autopct='%1.1f%%', 
            startangle=90, colors=['lightblue', 'lightcoral'])
    ax2.set_title('Class Distribution (%)')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Class distribution plot saved to {save_path}")


def save_data_summary(df: pd.DataFrame, save_path: Path):
    """
    Save comprehensive data summary to file.
    
    Args:
        df: Input DataFrame
        save_path: Path to save the summary
    """
    with open(save_path, 'w') as f:
        f.write("DATASET SUMMARY\n")
        f.write("=" * 50 + "\n\n")
        
        f.write(f"Shape: {df.shape}\n")
        f.write(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB\n\n")
        
        f.write("DATA TYPES\n")
        f.write("-" * 20 + "\n")
        for col, dtype in df.dtypes.items():
            f.write(f"{col}: {dtype}\n")
        f.write("\n")
        
        f.write("MISSING VALUES\n")
        f.write("-" * 20 + "\n")
        missing = df.isnull().sum()
        missing_pct = (missing / len(df)) * 100
        for col in df.columns:
            f.write(f"{col}: {missing[col]} ({missing_pct[col]:.2f}%)\n")
        f.write("\n")
        
        f.write("NUMERICAL FEATURES SUMMARY\n")
        f.write("-" * 30 + "\n")
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        for col in numerical_cols:
            f.write(f"{col}:\n")
            f.write(f"  Mean: {df[col].mean():.4f}\n")
            f.write(f"  Std: {df[col].std():.4f}\n")
            f.write(f"  Min: {df[col].min():.4f}\n")
            f.write(f"  Max: {df[col].max():.4f}\n")
            f.write(f"  Missing: {df[col].isnull().sum()}\n\n")
        
        f.write("CATEGORICAL FEATURES SUMMARY\n")
        f.write("-" * 30 + "\n")
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        for col in categorical_cols:
            f.write(f"{col}:\n")
            f.write(f"  Unique values: {df[col].nunique()}\n")
            f.write(f"  Missing: {df[col].isnull().sum()}\n")
            f.write(f"  Top values:\n")
            top_values = df[col].value_counts().head(5)
            for val, count in top_values.items():
                f.write(f"    {val}: {count}\n")
            f.write("\n")
    
    logger.info(f"Data summary saved to {save_path}")
