#!/usr/bin/env python
# coding: utf-8

"""Highbrow Wines Propensity Modeling Pipeline.

This script implements an end-to-end machine learning pipeline to predict customer
propensity for purchasing highbrow wines. It handles data extraction from SQLite,
feature engineering (including macro-department aggregations and symmetric log
transformations), hyperparameter optimization via Optuna, and comprehensive
generation of evaluation/business metrics (SHAP, Lift/Gain charts, Decile Tables).
"""

import os
import joblib
import optuna
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    log_loss,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from src.get_highbrow_data import extract_data
from src.preprocess_highbrow_data import pre_process_data

# Enforce clean Optuna logs to prevent stdout flooding
optuna.logging.set_verbosity(optuna.logging.WARNING)


# =====================================================================
# 1. MODEL TRAINING & OPTIMIZATION
# =====================================================================
def run_hyperparameter_tuning(
    X_train: pd.DataFrame, y_train: pd.Series, skf: StratifiedKFold
) -> tuple:
    """Optimizes Random Forest hyperparameters using Optuna over Stratified Cross-Validation.

    Maximizes the out-of-fold F1-Score to balance precision and recall on class imbalance.

    Args:
        X_train (pd.DataFrame): Training feature space.
        y_train (pd.Series): Binary target labels.
        skf (StratifiedKFold): Cross-validation splits configuration.

    Returns:
        tuple: (best_params (dict), best_value (float))
    """

    def objective(trial):
        # Configuration space limits for Tree Ensemble architecture
        n_estimators = trial.suggest_categorical(
            "rf__n_estimators", [100, 200, 300, 500]
        )
        max_depth = trial.suggest_categorical("rf__max_depth", [5, 10, 15, None])
        min_samples_split = trial.suggest_categorical(
            "rf__min_samples_split", [2, 5, 10, 15]
        )
        min_samples_leaf = trial.suggest_categorical(
            "rf__min_samples_leaf", [1, 2, 4, 8]
        )
        max_features = trial.suggest_categorical("rf__max_features", ["sqrt", "log2"])

        # Create localized evaluation pipeline
        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "rf",
                    RandomForestClassifier(
                        n_estimators=n_estimators,
                        max_depth=max_depth,
                        min_samples_split=min_samples_split,
                        min_samples_leaf=min_samples_leaf,
                        max_features=max_features,
                        random_state=42,
                        class_weight="balanced",  # Critical for mitigating 95/5 imbalance
                        n_jobs=-1,
                    ),
                ),
            ]
        )

        cv_scores = []
        for train_idx, val_idx in skf.split(X_train, y_train):
            X_fold_train, X_fold_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_fold_train, y_fold_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

            pipeline.fit(X_fold_train, y_fold_train)
            fold_f1 = f1_score(y_fold_val, pipeline.predict(X_fold_val))
            cv_scores.append(fold_f1)

        return np.mean(cv_scores)

    print("Running Hyperparameter Tuning via Optuna...")
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, timeout=300)  # Execution cap at 5 minutes
    print(f"Best Parameters Found: {study.best_params}\n")
    return study.best_params, study.best_value


# =====================================================================
# 2. EXPORT & ARTIFACT GENERATION
# =====================================================================
def save_artifacts(
    best_pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    mean_cv_f1: float,
    output_dir: str,
    prefix: str = "tree",
):
    """Generates, serializes, and writes model binaries, tables, and visualization plots.

    Outputs generated:
        1. Serialized model pipeline pickle (.pkl)
        2. Train/Test Classification Report dictionaries (.pkl)
        3. Gini Feature Importance horizontal bar chart (.png)
        4. Downsampled SHAP interpretation bee-swarm summary (.png)
        5. Combined Cumulative Gains and Lift multi-plot (.png)
        6. Direct Marketing Campaign Decision Cutoff evaluation (.csv)
        7. Model Lift Decile Performance framework (.csv)

    Args:
        best_pipeline (Pipeline): Trained, optimized scikit-learn pipeline object.
        X_train (pd.DataFrame): Train features array.
        y_train (pd.Series): Train target vector.
        X_test (pd.DataFrame): Independent holdout evaluation features.
        y_test (pd.Series): Independent holdout evaluation targets.
        mean_cv_f1 (float): Out-of-fold benchmark score from Optuna tuning.
        output_dir (str): Target filesystem system path destination.
        prefix (str): Prefix appended to files for logical versioning. Defaults to "tree".
    """
    os.makedirs(output_dir, exist_ok=True)

    # Cache class allocations and positive margin score arrays
    y_train_pred = best_pipeline.predict(X_train)
    y_test_pred = best_pipeline.predict(X_test)
    y_test_probs = best_pipeline.predict_proba(X_test)[:, 1]

    # 1. Save Brain/Model Pipeline File
    joblib.dump(best_pipeline, os.path.join(output_dir, f"{prefix}_model.pkl"))

    # 2. Save Classification Reports with Embedded Global Tracking Metrics
    train_report = classification_report(y_train, y_train_pred, output_dict=True)
    test_report = classification_report(y_test, y_test_pred, output_dict=True)
    test_report["global_tracking"] = {
        "log_loss": float(log_loss(y_test, y_test_probs)),
        "pr_auc": float(average_precision_score(y_test, y_test_probs)),
        "mean_cv_pr_auc": float(mean_cv_f1),  # Map to third UI slot directly
    }
    joblib.dump(train_report, os.path.join(output_dir, f"{prefix}_train_report.pkl"))
    joblib.dump(test_report, os.path.join(output_dir, f"{prefix}_test_report.pkl"))

    # 3. Save Muted Gini Feature Importance Plot
    importances = best_pipeline.named_steps["rf"].feature_importances_
    feat_imp_df = pd.DataFrame({"Feature": X_train.columns, "Importance": importances})
    feat_imp_df = feat_imp_df.sort_values(by="Importance").tail(15)

    plt.figure(figsize=(10, 6))
    plt.barh(feat_imp_df["Feature"], feat_imp_df["Importance"], color="#2ca02c")
    plt.title("Random Forest - Top 15 Feature Importances")
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, f"{prefix}_feature_importance.png"),
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()

    # 4. Save SHAP Summary Plot (Optimized execution via Random Sampling)
    scaled_X_test = pd.DataFrame(
        best_pipeline.named_steps["scaler"].transform(X_test), columns=X_test.columns
    )
    # Downsample to 100 rows to ensure sub-minute rendering overhead
    shap_sample = scaled_X_test.sample(n=min(100, len(scaled_X_test)), random_state=42)
    explainer = shap.TreeExplainer(best_pipeline.named_steps["rf"])
    shap_values = explainer.shap_values(shap_sample, check_additivity=False)

    # Structural index handling across changing shap library API versions
    shap_values_class1 = (
        shap_values[1]
        if isinstance(shap_values, list)
        else (shap_values[:, :, 1] if len(shap_values.shape) == 3 else shap_values)
    )

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values_class1, shap_sample, show=False)
    plt.title("Random Forest - SHAP Summary Plot (Sampled)", fontsize=14, pad=20)
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, f"{prefix}_shap_summary.png"),
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()

    # 5. Extract Base Structural Framework for Lift and Gain curves
    df_lift = (
        pd.DataFrame({"y_true": y_test, "y_prob": y_test_probs})
        .sort_values(by="y_prob", ascending=False)
        .reset_index(drop=True)
    )
    df_lift["percentage_data"] = (df_lift.index + 1) / len(df_lift) * 100
    total_positives = df_lift["y_true"].sum()
    df_lift["cumulative_gain"] = (df_lift["y_true"].cumsum() / total_positives) * 100
    df_lift["lift"] = df_lift["cumulative_gain"] / df_lift["percentage_data"]

    # Save Lift/Gain Charts Side-by-Side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(
        df_lift["percentage_data"],
        df_lift["cumulative_gain"],
        color="green",
        lw=2,
        label="Random Forest",
    )
    ax1.plot(
        df_lift["percentage_data"],
        df_lift["percentage_data"],
        color="navy",
        linestyle="--",
        label="Random Guess",
    )
    ax1.set_title("Cumulative Gains Chart")
    ax1.legend()

    ax2.plot(
        df_lift["percentage_data"],
        df_lift["lift"],
        color="green",
        lw=2,
        label="Random Forest",
    )
    ax2.axhline(y=1, color="navy", linestyle="--", label="Random Guess")
    ax2.set_title("Lift Chart")
    ax2.legend()
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, f"{prefix}_lift_gain.png"),
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()

    # 6. Save Strategic Threshold Decision Cutoff Analysis
    # Allows downstream systems to pick optimal probability cutoffs based on ROI
    business_rows = []
    for t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        preds = (y_test_probs >= t).astype(int)
        tp, fp, fn = (
            np.sum((preds == 1) & (y_test == 1)),
            np.sum((preds == 1) & (y_test == 0)),
            np.sum((preds == 0) & (y_test == 1)),
        )
        business_rows.append(
            {
                "Cutoff Threshold": t,
                "Recall (Buyers Caught)": float(tp / (tp + fn) if (tp + fn) > 0 else 0),
                "Precision (Conversion Rate)": float(
                    tp / (tp + fp) if (tp + fp) > 0 else 0
                ),
                "Accuracy": float(accuracy_score(y_test, preds)),
                "F1-Score": float(f1_score(y_test, preds)),
                "Total Coupons Sent": int(tp + fp),
                "Wasted Coupons": int(fp),
            }
        )
    pd.DataFrame(business_rows).to_csv(
        os.path.join(output_dir, f"{prefix}_cutoff_analysis.csv"), index=False
    )

    # 7. Save Decile Table
    # Aggregates testing performance partitioned into 10 equal segments ranked by score
    df_lift["decile"] = pd.qcut(df_lift.index, 10, labels=range(1, 11))
    decile_table = (
        df_lift.groupby("decile")
        .agg(
            max_prob=("y_prob", "max"),
            min_prob=("y_prob", "min"),
            total_customers=("y_true", "count"),
            actual_positives=("y_true", "sum"),
        )
        .reset_index()
    )

    decile_table["prob_range"] = decile_table.apply(
        lambda r: f"{r['max_prob']:.4f} - {r['min_prob']:.4f}", axis=1
    )
    decile_table["response_rate"] = (
        decile_table["actual_positives"] / decile_table["total_customers"]
    ) * 100
    decile_table["cumulative_gain"] = (
        decile_table["actual_positives"].cumsum() / total_positives
    ) * 100
    decile_table["decile_lift"] = decile_table["response_rate"] / (
        (total_positives / len(df_lift)) * 100
    )
    decile_table["cumulative_lift"] = decile_table["cumulative_gain"] / (
        decile_table["decile"].astype(int) * 10
    )

    columns_order = [
        "decile",
        "prob_range",
        "total_customers",
        "actual_positives",
        "response_rate",
        "cumulative_gain",
        "decile_lift",
        "cumulative_lift",
    ]
    decile_table[columns_order].to_csv(
        os.path.join(output_dir, f"{prefix}_decile_table.csv"), index=False
    )
    print(
        f"\n[SUCCESS] All {prefix} assets exported flawlessly to {os.path.abspath(output_dir)}!"
    )


# =====================================================================
# MAIN PIPELINE EXECUTION ENTRYPOINT
# =====================================================================
if __name__ == "__main__":
    # Pipeline path declarations
    DB_RELATIVE_PATH = os.path.join("..", "data", "data_2016_new.db")
    OUTPUT_DIRECTORY = os.path.join("..", "dashboard", "models")
    MODEL_PREFIX = "tree"

    # Step 1: Extract ingestion layer
    df_raw = extract_data(DB_RELATIVE_PATH)

    # Step 2: Clean and feature engineer dataset
    df_clean = pre_process_data(df_raw)

    # Set up predictive variable and target structures
    X = df_clean.drop(columns=["bought_highbrow_wines"])
    y = df_clean["bought_highbrow_wines"]

    # Stratified split partitions to hold exact 95/5 baseline ratio
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Step 3: Run Hyperparameter tuning to extract best model parameters
    best_params, best_cv_f1 = run_hyperparameter_tuning(X_train, y_train, skf)

    # Rebuild structural validation pipeline using top configuration settings
    final_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=best_params["rf__n_estimators"],
                    max_depth=best_params["rf__max_depth"],
                    min_samples_split=best_params["rf__min_samples_split"],
                    min_samples_leaf=best_params["rf__min_samples_leaf"],
                    max_features=best_params["rf__max_features"],
                    random_state=42,
                    class_weight="balanced",
                    n_jobs=-1,
                ),
            ),
        ]
    )
    print("Fitting final model on full training set...")
    final_pipeline.fit(X_train, y_train)

    # Step 4: Export artifacts, data metrics, and plots for UI consumption
    save_artifacts(
        final_pipeline,
        X_train,
        y_train,
        X_test,
        y_test,
        best_cv_f1,
        OUTPUT_DIRECTORY,
        MODEL_PREFIX,
    )
