#!/usr/bin/env python
# coding: utf-8

"""Highbrow Wines - Modular Analysis Pipeline.

This module establishes a production-ready machine learning workflow for predicting
highbrow wine purchasing behavior. The pipeline handles data extraction from a
local SQLite database, applies robust feature preprocessing (including categorical
encoding, domain-specific feature engineering, and symmetric log scaling), and
optimizes a balanced Logistic Regression model via Optuna cross-validation.

Design Patterns:
    - Separation of Concerns (Extraction, Preprocessing, Modeling, Execution)
    - Deterministic splitting and optimization seeds for reproducibility.
    - Automatic deployment artifact serialization for analytical dashboards.
"""

import os
import sys
import sqlite3
import joblib
import optuna
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    classification_report,
    average_precision_score,
    log_loss,
    accuracy_score,
    f1_score,
)

# Suppress verbose hyperparameter tuning outputs to keep execution logs clean
optuna.logging.set_verbosity(optuna.logging.WARNING)
from src.get_highbrow_data import extract_data
from src.preprocess_highbrow_data import pre_process_data

# ==========================================
# 1. MODELING & EVALUATION HELPER FUNCTIONS
# ==========================================


def get_stratified_sample(
    df: pd.DataFrame, target_series: pd.Series, n_per_class: int = 50
) -> pd.DataFrame:
    """Generates a perfectly balanced, stratified sample from the index matrix.

    Primarily leveraged to downsample background distributions for high-overhead
    analytical tools like SHAP calculations without inducing class representation bias.

    Args:
        df (pd.DataFrame): Source feature matrix.
        target_series (pd.Series): Corresponding target series array.
        n_per_class (int, optional): Number of elements to extract per label class. Defaults to 50.

    Returns:
        pd.DataFrame: Sampled feature matrix containing exactly (n_per_class * classes) observations.
    """
    if not df.index.equals(target_series.index):
        target_series = target_series.loc[df.index]
    return df.groupby(target_series, group_keys=False).apply(
        lambda x: x.sample(min(len(x), n_per_class), random_state=42)
    )


def run_optimization_and_evaluation(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    output_dir: str,
    model_prefix: str = "linear",
) -> None:
    """Executes hyperparameter optimization, fits the production pipeline, and saves analytics.

    The execution routine coordinates:
        1. Multi-trial Optuna parameter exploration targeting Precision-Recall AUC (PR-AUC).
        2. Final pipeline training using optimal regularization frameworks.
        3. Model validation reporting via log-loss, precision, recall, and F1.
        4. Serializing model pipelines and performance dictionaries.
        5. Plotting directional coefficient charts and local SHAP summary outputs.
        6. Building Lift/Gain profiling and cost-threshold matrix CSV exports.

    Args:
        X_train (pd.DataFrame): Training feature space.
        X_test (pd.DataFrame): Testing evaluation feature space.
        y_train (pd.Series): Training labels.
        y_test (pd.Series): Evaluation validation labels.
        output_dir (str): Directory where serialized graphs, charts, and metrics are written.
        model_prefix (str, optional): String filename identifier prefix. Defaults to "linear".
    """
    os.makedirs(output_dir, exist_ok=True)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    def objective(trial):
        """Optuna search space and inner cross-validation objective loop."""
        c_param = trial.suggest_float("classifier__C", 1e-4, 100.0, log=True)
        penalty_param = trial.suggest_categorical("classifier__penalty", ["l1", "l2"])

        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    # Logistic Regression configured with balanced class weights due to severe target imbalance
                    LogisticRegression(
                        C=c_param,
                        penalty=penalty_param,
                        solver="saga",
                        class_weight="balanced",
                        max_iter=2000,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        )

        cv_pr_aucs = []
        for train_idx, val_idx in skf.split(X_train, y_train):
            X_fold_train, X_fold_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_fold_train, y_fold_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

            pipeline.fit(X_fold_train, y_fold_train)
            val_probs = pipeline.predict_proba(X_fold_val)[:, 1]
            cv_pr_aucs.append(average_precision_score(y_fold_val, val_probs))

        return np.mean(cv_pr_aucs)

    # Initialize hyperparameter exploration targeting PR-AUC maximization
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=20)

    print("\n" + "=" * 60)
    print(f"Best CV PR-AUC Score: {study.best_value:.4f}")
    print("=" * 60)

    # Train Final Production Model using the winning hyperparameters discovered by Optuna
    best_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=study.best_params["classifier__C"],
                    penalty=study.best_params["classifier__penalty"],
                    solver="saga",
                    class_weight="balanced",
                    max_iter=3000,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    best_pipeline.fit(X_train, y_train)

    # Inference scoring across splits
    y_train_pred = best_pipeline.predict(X_train)
    y_test_pred = best_pipeline.predict(X_test)
    y_test_probs = best_pipeline.predict_proba(X_test)[:, 1]
    test_logloss = log_loss(y_test, y_test_probs)
    final_test_pr_auc = average_precision_score(y_test, y_test_probs)

    print("\nTEST SET CLASSIFICATION REPORT")
    print(classification_report(y_test, y_test_pred))

    # --- SERIALIZATION ---
    # Serialize the optimized production model artifact
    model_path = os.path.join(output_dir, f"{model_prefix}_model.pkl")
    joblib.dump(best_pipeline, model_path)
    print(f"[✓] Saved Brain: {model_path}")

    # Export statistical evaluation records to disk
    train_report_dict = classification_report(y_train, y_train_pred, output_dict=True)
    test_report_dict = classification_report(y_test, y_test_pred, output_dict=True)
    test_report_dict["global_tracking"] = {
        "log_loss": float(test_logloss),
        "pr_auc": float(final_test_pr_auc),
        "mean_cv_pr_auc": float(study.best_value),
    }
    joblib.dump(
        train_report_dict, os.path.join(output_dir, f"{model_prefix}_train_report.pkl")
    )
    joblib.dump(
        test_report_dict, os.path.join(output_dir, f"{model_prefix}_test_report.pkl")
    )

    # Extract and plot Top directional coefficients
    coefs = best_pipeline.named_steps["classifier"].coef_[0]
    feat_imp_df = pd.DataFrame({"Feature": X_train.columns, "Coefficient": coefs})
    feat_imp_df["Abs_Coefficient"] = feat_imp_df["Coefficient"].abs()
    feat_imp_df = feat_imp_df.sort_values(by="Abs_Coefficient").tail(15)

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#1f77b4" if c >= 0 else "#d62728" for c in feat_imp_df["Coefficient"]]
    ax.barh(feat_imp_df["Feature"], feat_imp_df["Coefficient"], color=colors)
    ax.set_title("Linear Model - Top Feature Coefficients")
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, f"{model_prefix}_feature_importance.png"), dpi=150
    )
    plt.close()

    # Generate and export Local SHAP Explainability Summaries
    print("Extracting SHAP values...")
    shap_sample_raw = get_stratified_sample(X_test, y_test, n_per_class=50)
    scaled_X_test = best_pipeline.named_steps["scaler"].transform(X_test)
    scaled_shap_sample = best_pipeline.named_steps["scaler"].transform(shap_sample_raw)

    explainer = shap.LinearExplainer(
        best_pipeline.named_steps["classifier"], scaled_X_test
    )
    shap_output = explainer(scaled_shap_sample)
    shap_values = (
        shap_output.values[:, :, 1]
        if len(shap_output.shape) == 3
        else shap_output.values
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(
        shap_values, scaled_shap_sample, feature_names=X_test.columns, show=False
    )
    plt.title("Linear Model - SHAP Summary Plot", fontsize=14, pad=20)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{model_prefix}_shap_summary.png"), dpi=150)
    plt.close()

    # Generate Cumulative Gains and Lift charting arrays
    df_lift = (
        pd.DataFrame({"y_true": y_test, "y_prob": y_test_probs})
        .sort_values(by="y_prob", ascending=False)
        .reset_index(drop=True)
    )
    df_lift["percentage_data"] = (df_lift.index + 1) / len(df_lift) * 100
    df_lift["cumulative_gain"] = (df_lift["y_true"].cumsum() / y_test.sum()) * 100
    df_lift["lift"] = df_lift["cumulative_gain"] / df_lift["percentage_data"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(
        df_lift["percentage_data"],
        df_lift["cumulative_gain"],
        color="darkorange",
        lw=2,
        label="Model",
    )
    ax1.plot(
        df_lift["percentage_data"],
        df_lift["percentage_data"],
        color="navy",
        linestyle="--",
        label="Random",
    )
    ax1.set_title("Cumulative Gains Chart")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(
        df_lift["percentage_data"],
        df_lift["lift"],
        color="darkorange",
        lw=2,
        label="Model",
    )
    ax2.axhline(y=1, color="navy", linestyle="--", label="Random")
    ax2.set_title("Lift Chart")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{model_prefix}_lift_gain.png"), dpi=150)
    plt.close()

    # Build and map Threshold Cutoff Financial Tables for conversion analysis
    thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    business_rows = []
    for t in thresholds:
        preds = (y_test_probs >= t).astype(int)
        tp = np.sum((preds == 1) & (y_test == 1))
        fp = np.sum((preds == 1) & (y_test == 0))
        fn = np.sum((preds == 0) & (y_test == 1))

        business_rows.append(
            {
                "Cutoff Threshold": t,
                "Recall (Buyers Caught)": float(tp / (tp + fn)) if (tp + fn) > 0 else 0,
                "Precision (Conversion Rate)": (
                    float(tp / (tp + fp)) if (tp + fp) > 0 else 0
                ),
                "Accuracy": float(accuracy_score(y_test, preds)),
                "F1-Score": float(f1_score(y_test, preds)),
                "Total Coupons Sent": int(tp + fp),
                "Wasted Coupons": int(fp),
            }
        )
    pd.DataFrame(business_rows).to_csv(
        os.path.join(output_dir, f"{model_prefix}_cutoff_analysis.csv"), index=False
    )
    print("[✓] All metrics, plots, and thresholds exported successfully.")


# ==========================================
# 2. EXECUTION PIPELINE
# ==========================================

if __name__ == "__main__":
    # Define underlying database location path parameters
    DATABASE_SUBPATH = os.path.join("..", "data", "data_2016_new.db")
    df_raw = extract_data(DATABASE_SUBPATH, table_name="highbrow")

    # Clean and construct training features
    df_cleaned = pre_process_data(df_raw)

    # Isolate targets from predictive features
    X = df_cleaned.drop(columns=["bought_highbrow_wines"])
    y = df_cleaned["bought_highbrow_wines"]

    # Stratified Train/Test split configuration to handle severe class discrepancy
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    # Define model storage output sink and execute pipeline modeling
    OUTPUT_DIRECTORY = os.path.join("..", "dashboard", "models")
    run_optimization_and_evaluation(X_train, X_test, y_train, y_test, OUTPUT_DIRECTORY)
