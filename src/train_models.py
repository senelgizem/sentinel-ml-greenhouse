import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    f1_score,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import GridSearchCV


# -----------------------------
# Paths to  CSV files
# -----------------------------
TRAIN_PATH = "../data/Training_samples.csv"
TEST_PATH = "../data/Validation_samples.csv"


# -----------------------------
# Data loading & cleaning
# -----------------------------
def load_clean_training_data(filepath, min_class_count=10):
    """
    Load training data from CSV.
    Assumes first column = label, remaining columns = features.
    Filters out classes with fewer than min_class_count samples.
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

    return X, y


def load_test_data(filepath):
    """
    Load test/validation data from CSV.
    Assumes first column = label, remaining columns = features.
    """
    df = pd.read_csv(filepath, dtype=float)
    y = df.iloc[:, 0]
    X = df.iloc[:, 1:]
    return X, y


# -----------------------------
# Plotting helpers
# -----------------------------
def plot_feature_importances(model, feature_names, top_n=20, title="Feature Importances"):
    importances = model.feature_importances_
    fi_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(top_n)
    )

    plt.figure(figsize=(10, 6))
    sns.barplot(data=fi_df, x="Importance", y="Feature")
    plt.title(title)
    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(y_true, y_pred, normalize=False, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        cm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    labels = np.unique(np.concatenate((y_true, y_pred)))

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f" if normalize else "d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.show()


# -----------------------------
# Models
# -----------------------------
def train_baseline_rf(X_train, y_train, X_test, y_test):
    print("\n===== Random Forest (Baseline) =====")
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    f1 = f1_score(y_test, y_pred, average="macro")
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.3f}")
    print(f"F1 macro: {f1:.3f}")
    print("\nClassification report:\n", classification_report(y_test, y_pred, digits=3))


def train_lgbm_base(X_train, y_train, X_test, y_test):
    print("\n===== LightGBM (Base Model) =====")
    model = LGBMClassifier(
        learning_rate=0.01,
        max_depth=3,
        num_leaves=10,
        min_data_in_leaf=40,
        force_col_wise=True,
        random_state=42,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    f1 = f1_score(y_test, y_pred, average="macro")
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.3f}")
    print(f"F1 macro: {f1:.3f}")
    print("\nClassification report:\n", classification_report(y_test, y_pred, digits=3))

    plot_feature_importances(
        model, X_train.columns, title="Top 20 Feature Importances (Base LGBM)"
    )

    return model


def tune_lgbm(X_train, y_train):
    print("\n===== LightGBM (Hyperparameter Tuning) =====")
    param_grid = {
        "learning_rate": [0.01, 0.05, 0.1],
        "num_leaves": [10, 20, 30],
        "max_depth": [3, 5, -1],
        "min_data_in_leaf": [20, 40],
        "feature_fraction": [0.8, 1.0],
    }
    lgbm = LGBMClassifier(
        class_weight="balanced",
        force_col_wise=True,
        random_state=42,
    )

    grid = GridSearchCV(
        estimator=lgbm,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=3,
        verbose=1,
        n_jobs=-1,
    )

    grid.fit(X_train, y_train)
    print("Best parameters (LGBM):", grid.best_params_)
    print("Best CV F1 macro (LGBM):", grid.best_score_)

    return grid.best_estimator_


def tune_xgb(X_train, y_train):
    print("\n===== XGBoost (Hyperparameter Tuning) =====")
    param_grid = {
        "learning_rate": [0.01, 0.1],
        "max_depth": [3, 6, 10],
        "n_estimators": [100, 300],
        "subsample": [0.7, 1.0],
        "colsample_bytree": [0.8, 1.0],
    }

    xgb = XGBClassifier(
        use_label_encoder=False,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
    )

    grid = GridSearchCV(
        estimator=xgb,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=3,
        verbose=1,
        n_jobs=-1,
    )

    grid.fit(X_train, y_train)
    print("Best parameters (XGB):", grid.best_params_)
    print("Best CV F1 macro (XGB):", grid.best_score_)

    return grid.best_estimator_


# -----------------------------
# Main
# -----------------------------
def main():
    print("Loading data...")
    X_train, y_train = load_clean_training_data(TRAIN_PATH)
    X_test, y_test = load_test_data(TEST_PATH)

    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

    # Baseline RF
    train_baseline_rf(X_train, y_train, X_test, y_test)

    # Base LGBM
    base_lgbm = train_lgbm_base(X_train, y_train, X_test, y_test)

    # Tuned LGBM
    best_lgbm = tune_lgbm(X_train, y_train)
    y_pred_lgbm = best_lgbm.predict(X_test)
    print("\n===== Tuned LGBM (Test) =====")
    print("Accuracy:", accuracy_score(y_test, y_pred_lgbm))
    print("F1 macro:", f1_score(y_test, y_pred_lgbm, average="macro"))
    print("\nClassification report:\n", classification_report(y_test, y_pred_lgbm, digits=3))
    plot_feature_importances(
        best_lgbm, X_train.columns, title="Top 20 Feature Importances (Tuned LGBM)"
    )
    plot_confusion_matrix(
        y_test, y_pred_lgbm, normalize=False, title="LGBM Confusion Matrix (Counts)"
    )
    plot_confusion_matrix(
        y_test, y_pred_lgbm, normalize=True, title="LGBM Confusion Matrix (Normalized)"
    )

    # Tuned XGBoost
    best_xgb = tune_xgb(X_train, y_train)
    y_pred_xgb = best_xgb.predict(X_test)
    print("\n===== Tuned XGBoost (Test) =====")
    print("Accuracy:", accuracy_score(y_test, y_pred_xgb))
    print("F1 macro:", f1_score(y_test, y_pred_xgb, average="macro"))
    print("\nClassification report:\n", classification_report(y_test, y_pred_xgb, digits=3))
    plot_confusion_matrix(
        y_test, y_pred_xgb, normalize=False, title="XGBoost Confusion Matrix (Counts)"
    )
    plot_confusion_matrix(
        y_test, y_pred_xgb, normalize=True, title="XGBoost Confusion Matrix (Normalized)"
    )


if __name__ == "__main__":
    main()
