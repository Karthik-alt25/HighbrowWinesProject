#!/usr/bin/env python
# coding: utf-8

"""Highbrow Wines Propensity Modeling Pipeline.

This script implements an end-to-end machine learning architecture to predict
customer propensity for purchasing luxury ('highbrow') wines. It extracts raw
customer data from a SQLite warehouse, runs deterministic data engineering
transformations, evaluates gradient-boosted trees via an automated Optuna
search space, and exports ready-to-serve serialization metrics and evaluation charts.
"""

import os
import logging
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import optuna
import xgboost as xgb
import lightgbm as lgb
import shap
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    average_precision_score,
    accuracy_score,
    f1_score,
    log_loss,
    classification_report,
)
from src.get_highbrow_data import extract_data
from src.preprocess_highbrow_data import pre_process_data

# =====================================================================
# SYSTEM INITIALIZATION & LOGGING SETUP
# =====================================================================
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("HighbrowWinesPipeline")


# ==========================================
# 1. HYPERPARAMETER OPTIMIZATION
# ==========================================
def optimize_hyperparameters(
    X_train: pd.DataFrame, y_train: pd.Series, skf: StratifiedKFold, n_trials: int = 100
) -> optuna.study.Study:
    """Runs automated Bayesian hyperparameter tuning across competing tree frameworks.

    This engine trains and compares XGBoost and LightGBM models over stratified
    cross-validation folds, optimizing explicitly for Precision-Recall Area Under Curve
    (PR-AUC) due to severe class imbalance (~95/5 ratio).

    Args:
        X_train (pd.DataFrame): Training feature matrix.
        y_train (pd.Series): Training labels.
        skf (StratifiedKFold): Pre-configured cross-validation split strategy object.
        n_trials (int, optional): Total iterations allocated to the search study. Defaults to 30.

    Returns:
        optuna.study.Study: The complete optimization study object containing model parameters.
    """
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        # 1. Framework Allocation Search Space
        model_type = trial.suggest_categorical("model_type", ["xgboost", "lightgbm"])

        if model_type == "xgboost":
            params = {
                "n_estimators": trial.suggest_int("xgb_n_estimators", 100, 800),
                "max_depth": trial.suggest_int("xgb_max_depth", 3, 10),
                "learning_rate": trial.suggest_float(
                    "xgb_learning_rate", 0.01, 0.2, log=True
                ),
                "subsample": trial.suggest_float("xgb_subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float(
                    "xgb_colsample_bytree", 0.6, 1.0
                ),
                "scale_pos_weight": trial.suggest_float(
                    "xgb_scale_pos_weight", 10.0, 25.0
                ),  # Imbalance penalty adjustment
                "random_state": 42,
                "n_jobs": -1,
                "eval_metric": "logloss",
            }
            model = xgb.XGBClassifier(**params)
        else:
            params = {
                "n_estimators": trial.suggest_int("lgb_n_estimators", 100, 800),
                "max_depth": trial.suggest_int("lgb_max_depth", 3, 10),
                "num_leaves": trial.suggest_int("lgb_num_leaves", 15, 127),
                "learning_rate": trial.suggest_float(
                    "lgb_learning_rate", 0.01, 0.2, log=True
                ),
                "subsample": trial.suggest_float("lgb_subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float(
                    "lgb_colsample_bytree", 0.6, 1.0
                ),
                "scale_pos_weight": trial.suggest_float(
                    "lgb_scale_pos_weight", 10.0, 25.0
                ),
                "random_state": 42,
                "n_jobs": -1,
                "verbose": -1,
            }
            model = lgb.LGBMClassifier(**params)

        # 2. Stratified Out-Of-Fold Cross-Validation Evaluation Loop
        cv_pr_aucs = []
        for train_idx, val_idx in skf.split(X_train, y_train):
            X_fold_train, X_fold_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_fold_train, y_fold_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

            model.fit(X_fold_train, y_fold_train)
            val_probs = model.predict_proba(X_fold_val)[:, 1]

            # Use average precision score to evaluate model performance under skew
            cv_pr_aucs.append(average_precision_score(y_fold_val, val_probs))

        return np.mean(cv_pr_aucs)

    study = optuna.create_study(direction="maximize")
    logger.info(
        f"Launching Optuna Parameter Search Space for {n_trials} cross-validated evaluation runs..."
    )
    study.optimize(objective, n_trials=n_trials)
    return study


# ==========================================
# 4. BUSINESS TARGET VALIDATION METRICS
# ==========================================
def generate_business_metrics(
    y_true: pd.Series,
    probs: np.ndarray,
    thresholds: list = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
) -> pd.DataFrame:
    """Maps continuous validation probability distributions to business KPIs over thresholds.

    Translates mathematical model probabilities into real-world business outcomes,
    tracking coupon spend efficiency and true positive catch rates.

    Args:
        y_true (pd.Series): Actual baseline response vector.
        probs (np.ndarray): Generated probability arrays outputted by the model.
        thresholds (list, optional): Numerical target cutoffs to step analyze. Defaults to [0.3 to 0.9].

    Returns:
        pd.DataFrame: High-level tactical KPI metrics sheet containing estimated conversion and waste counts.
    """
    rows = []
    for t in thresholds:
        preds = (probs >= t).astype(int)
        tp = np.sum((preds == 1) & (y_true == 1))
        fp = np.sum((preds == 1) & (y_true == 0))
        fn = np.sum((preds == 0) & (y_true == 1))

        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        acc = accuracy_score(y_true, preds)
        f1 = f1_score(y_true, preds)

        rows.append(
            {
                "Cutoff Threshold": t,
                "Recall (Buyers Caught %)": f"{recall:.1%}",
                "Precision (Conversion %)": f"{precision:.1%}",
                "Accuracy": f"{acc:.1%}",
                "F1-Score": f"{f1:.3f}",
                "Total Coupons Sent": int(tp + fp),
                "Miscalculations (Wasted Coupons)": int(fp),
            }
        )
    return pd.DataFrame(rows)


# ==========================================
# 5. ARTIFACT GENERATION & EXPORTS
# ==========================================
def save_artifacts(
    best_model,
    winning_type: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    test_probs: np.ndarray,
    study: optuna.study.Study,
    output_dir: str,
    model_prefix: str = "boosting",
):
    """Generates, serializes, and saves evaluation metrics, plots, and models to storage.

    Exports binary model artifacts, feature importance graphs, downstream tracking reports,
    and SHAP summary matrices to support production systems and dashboard interfaces.

    Args:
        best_model: Trained high-performing model instance.
        winning_type (str): Categorical designation identifying the frame architecture ('xgboost'/'lightgbm').
        X_train (pd.DataFrame): Training feature values dataset.
        y_train (pd.Series): Training ground truth vector.
        X_test (pd.DataFrame): Evaluation feature testing matrix.
        y_test (pd.Series): Evaluation ground truth testing labels.
        test_probs (np.ndarray): Probability arrays calculated against the test partition.
        study (optuna.study.Study): Optimization search historical run record.
        output_dir (str): Operating directory path to write output structures.
        model_prefix (str, optional): Target prefix naming file exports. Defaults to "boosting".
    """
    os.makedirs(output_dir, exist_ok=True)

    # 5.1. Model Binary Serialization
    model_path = os.path.join(output_dir, f"{model_prefix}_model.pkl")
    joblib.dump(best_model, model_path)
    logger.info(f"[✓] Saved model artifact file: {model_path}")

    # 5.2. Classification Reports Generation
    y_train_pred = best_model.predict(X_train)
    y_test_pred = best_model.predict(X_test)
    train_report_dict = classification_report(y_train, y_train_pred, output_dict=True)
    test_report_dict = classification_report(y_test, y_test_pred, output_dict=True)

    test_report_dict["global_tracking"] = {
        "log_loss": float(log_loss(y_test, test_probs)),
        "pr_auc": float(average_precision_score(y_test, test_probs)),
        "mean_cv_pr_auc": float(study.best_value),
    }
    joblib.dump(
        train_report_dict, os.path.join(output_dir, f"{model_prefix}_train_report.pkl")
    )
    joblib.dump(
        test_report_dict, os.path.join(output_dir, f"{model_prefix}_test_report.pkl")
    )

    # 5.3. Structural Feature Importance Graphing
    importances = best_model.feature_importances_
    feat_imp_df = pd.DataFrame({"Feature": X_train.columns, "Importance": importances})
    feat_imp_df = feat_imp_df.sort_values(by="Importance", ascending=True).tail(15)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(feat_imp_df["Feature"], feat_imp_df["Importance"], color="#9467bd")
    ax.set_title(f"{winning_type.upper()} - Top 15 Feature Importances")
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, f"{model_prefix}_feature_importance.png"), dpi=150
    )
    plt.close()

    # 5.4. Explainable AI SHAP Extraction (Optimized Stratified Sub-sampling)
    logger.info("Extracting stratified sub-sample SHAP values matrix...")
    shap_sample = X_test.groupby(y_test, group_keys=False).apply(
        lambda x: x.sample(min(len(x), 100), random_state=42)
    )
    explainer = shap.TreeExplainer(best_model)
    shap_values = explainer.shap_values(shap_sample, check_additivity=False)

    # Standardize variance across disparate library outputs formats
    shap_val_class = (
        shap_values[1]
        if isinstance(shap_values, list) and len(shap_values) > 1
        else (shap_values[:, :, 1] if len(shap_values.shape) == 3 else shap_values)
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(shap_val_class, shap_sample, show=False)
    plt.title(
        f"{winning_type.upper()} - SHAP Summary Plot (Sampled)", fontsize=14, pad=20
    )
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{model_prefix}_shap_summary.png"), dpi=150)
    plt.close()

    # 5.5. Lift and Gain Curve Verification Charts
    df_lift = (
        pd.DataFrame({"y_true": y_test, "y_prob": test_probs})
        .sort_values(by="y_prob", ascending=False)
        .reset_index(drop=True)
    )
    df_lift["percentage_data"] = (df_lift.index + 1) / len(df_lift) * 100
    df_lift["cumulative_gain"] = (df_lift["y_true"].cumsum() / y_test.sum()) * 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(
        df_lift["percentage_data"],
        df_lift["cumulative_gain"],
        color="#9467bd",
        lw=2,
        label=winning_type.upper(),
    )
    ax1.plot([0, 100], [0, 100], "k--", label="Random Guess")
    ax1.set_title("Cumulative Gains Chart")
    ax1.legend()

    ax2.plot(
        df_lift["percentage_data"],
        df_lift["cumulative_gain"] / df_lift["percentage_data"],
        color="#9467bd",
        lw=2,
    )
    ax2.axhline(y=1, color="k", linestyle="--")
    ax2.set_title("Lift Chart")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{model_prefix}_lift_gain.png"), dpi=150)
    plt.close()

    # 5.6. Marketing Decile Segmentation Table Export
    total_positives = y_test.sum()
    overall_response_rate = (total_positives / len(y_test)) * 100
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
    decile_table["decile_lift"] = decile_table["response_rate"] / overall_response_rate
    decile_table["cumulative_lift"] = decile_table["cumulative_gain"] / (
        decile_table["decile"].astype(int) * 10
    )

    decile_table = decile_table[
        [
            "decile",
            "prob_range",
            "total_customers",
            "actual_positives",
            "response_rate",
            "cumulative_gain",
            "decile_lift",
            "cumulative_lift",
        ]
    ]
    decile_table.to_csv(
        os.path.join(output_dir, f"{model_prefix}_decile_table.csv"), index=False
    )
    logger.info(
        "[✓] All system verification visualization and tabular artifacts successfully saved."
    )


# ==========================================
# 6. PIPELINE ORCHESTRATION EXECUTION
# ==========================================
def main():
    """Main execution orchestrator coordinating the analytical modeling workflow."""
    # 6.1. Environment Path Configuration
    base_dir = r"c:\Users\kkk9pxq\Downloads\HighbrowWines"
    db_path = os.path.join(base_dir, "data", "data_2016_new.db")
    output_dir = os.path.join(base_dir, "dashboard", "models")

    # 6.2. Ingestion & Transformation Phase
    df_raw = extract_data(db_path)
    df_clean = pre_process_data(df_raw)

    # 6.3. Splitting Phase
    X = df_clean.drop(columns=["bought_highbrow_wines"])
    y = df_clean["bought_highbrow_wines"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # 6.4. Bayesian Search Hyperparameter Search Phase
    study = optimize_hyperparameters(X_train, y_train, skf, n_trials=30)
    best_params = study.best_params
    winning_type = best_params["model_type"]

    logger.info(
        f"Hyperparameter optimization complete. Best CV PR-AUC: {study.best_value:.4f} via {winning_type}"
    )

    # 6.5. Winning Framework Reconstruction & Fitting Phase
    if winning_type == "xgboost":
        final_params = {
            "n_estimators": best_params["xgb_n_estimators"],
            "max_depth": best_params["xgb_max_depth"],
            "learning_rate": best_params["xgb_learning_rate"],
            "subsample": best_params["xgb_subsample"],
            "colsample_bytree": best_params["xgb_colsample_bytree"],
            "scale_pos_weight": best_params["xgb_scale_pos_weight"],
            "random_state": 42,
            "n_jobs": -1,
            "eval_metric": "logloss",
        }
        best_model = xgb.XGBClassifier(**final_params)
    else:
        final_params = {
            "n_estimators": best_params["lgb_n_estimators"],
            "max_depth": best_params["lgb_max_depth"],
            "num_leaves": best_params["lgb_num_leaves"],
            "learning_rate": best_params["lgb_learning_rate"],
            "subsample": best_params["lgb_subsample"],
            "colsample_bytree": best_params["lgb_colsample_bytree"],
            "scale_pos_weight": best_params["lgb_scale_pos_weight"],
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        }
        best_model = lgb.LGBMClassifier(**final_params)

    # Final training pass using all available training partition records
    best_model.fit(X_train, y_train)
    test_probs = best_model.predict_proba(X_test)[:, 1]

    # 6.6. Artifact Export Phase
    save_artifacts(
        best_model,
        winning_type,
        X_train,
        y_train,
        X_test,
        y_test,
        test_probs,
        study,
        output_dir,
    )
    logger.info("Pipeline executed fully without errors.")
    print("hello world")


if __name__ == "__main__":
    main()
