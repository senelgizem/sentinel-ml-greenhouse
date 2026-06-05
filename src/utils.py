"""
Utility functions for data loading, preprocessing, and visualization.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from pathlib import Path


def create_output_dirs(base_path="outputs"):
    """
    Create output directory structure for results.
    
    Parameters
    ----------
    base_path : str, optional
        Base output directory path
    """
    output_dirs = [
        base_path,
        f"{base_path}/feature_importance",
        f"{base_path}/confusion_matrices",
        f"{base_path}/classification_reports",
    ]
    
    for directory in output_dirs:
        Path(directory).mkdir(parents=True, exist_ok=True)
    
    return output_dirs


def save_figure(fig, filename, output_dir="outputs"):
    """
    Save matplotlib figure to file.
    
    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save
    filename : str
        Output filename
    output_dir : str, optional
        Output directory path
    """
    filepath = Path(output_dir) / filename
    filepath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {filepath}")
    plt.close(fig)


def load_clean_training_data(filepath, min_class_count=10):
    """
    Load training data from CSV.
    
    Assumes first column = label, remaining columns = features.
    Filters out classes with fewer than min_class_count samples.
    
    Parameters
    ----------
    filepath : str
        Path to training CSV file
    min_class_count : int, optional
        Minimum samples per class to retain
        
    Returns
    -------
    X : pd.DataFrame
        Feature matrix
    y : pd.Series
        Target labels
    """
    df = pd.read_csv(filepath, dtype=float)
    y = df.iloc[:, 0]
    X = df.iloc[:, 1:]

    # Filter out rare classes
    class_counts = y.value_counts()
    valid_classes = class_counts[class_counts >= min_class_count].index
    mask = y.isin(valid_classes)

    X, y = X[mask], y[mask]
    X = X.dropna()
    y = y.loc[X.index]

    print(f"✓ Loaded training data: {X.shape}")
    print(f"  Classes: {sorted(y.unique())}")
    print(f"  Class distribution: {y.value_counts().to_dict()}")
    
    return X, y


def load_test_data(filepath):
    """
    Load test/validation data from CSV.
    
    Assumes first column = label, remaining columns = features.
    
    Parameters
    ----------
    filepath : str
        Path to test CSV file
        
    Returns
    -------
    X : pd.DataFrame
        Feature matrix
    y : pd.Series
        Target labels
    """
    df = pd.read_csv(filepath, dtype=float)
    y = df.iloc[:, 0]
    X = df.iloc[:, 1:]
    
    print(f"✓ Loaded test data: {X.shape}")
    print(f"  Classes: {sorted(y.unique())}")
    print(f"  Class distribution: {y.value_counts().to_dict()}")
    
    return X, y


def plot_feature_importances(model, feature_names, top_n=20, title="Feature Importances", 
                            save_path=None, show=True):
    """
    Plot feature importances from a trained model.
    
    Parameters
    ----------
    model : estimator
        Trained model with feature_importances_ attribute
    feature_names : array-like
        Feature names
    top_n : int, optional
        Number of top features to display
    title : str, optional
        Plot title
    save_path : str, optional
        Path to save figure
    show : bool, optional
        Whether to show the plot
    """
    importances = model.feature_importances_
    fi_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(top_n)
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=fi_df, x="Importance", y="Feature", ax=ax, palette="viridis")
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel("Importance", fontsize=12)
    ax.set_ylabel("Feature", fontsize=12)
    
    if save_path:
        save_figure(fig, save_path)
    elif show:
        plt.tight_layout()
        plt.show()
    
    return fig, fi_df


def plot_confusion_matrix(y_true, y_pred, normalize=False, title="Confusion Matrix", 
                         save_path=None, show=True):
    """
    Plot confusion matrix.
    
    Parameters
    ----------
    y_true : array-like
        True labels
    y_pred : array-like
        Predicted labels
    normalize : bool, optional
        Whether to normalize values
    title : str, optional
        Plot title
    save_path : str, optional
        Path to save figure
    show : bool, optional
        Whether to show the plot
    """
    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        cm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    labels = np.unique(np.concatenate((y_true, y_pred)))

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f" if normalize else "d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
        cbar_kws={'label': 'Percentage (%)' if normalize else 'Count'}
    )
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    
    if save_path:
        save_figure(fig, save_path)
    elif show:
        plt.tight_layout()
        plt.show()
    
    return fig


def print_results_summary(model_name, accuracy, f1_score, classification_report):
    """
    Print formatted results summary.
    
    Parameters
    ----------
    model_name : str
        Name of the model
    accuracy : float
        Model accuracy
    f1_score : float
        F1 score
    classification_report : str
        Classification report from sklearn
    """
    print("\n" + "="*50)
    print(f"  {model_name}")
    print("="*50)
    print(f"Accuracy:  {accuracy:.3f}")
    print(f"F1 (macro): {f1_score:.3f}")
    print("\nClassification Report:")
    print(classification_report)
