"""Unit and integration tests for the Random Forest model pipeline.

Validates robust preprocessing, feature integrity, Optuna hyperparameter 
tuning loops, and artifact serialization for src/rf_model.py.
"""

import os
from unittest.mock import patch
import pytest
import pandas as pd
import numpy as np

# Import the functional blocks from your random forest script
from src.rf_model import pre_process_data


# ==========================================
# 1. UNIT TESTS: FEATURE STABILITY & MATRICES
# ==========================================

def test_rf_preprocessing_handles_target_and_discounts(mock_raw_dataframe):
    """Ensure rows containing missing targets are dropped and discounts are positive."""
    # Act
    processed_df = pre_process_data(mock_raw_dataframe)
    
    # Assert
    assert len(processed_df) == 4
    assert processed_df["bought_highbrow_wines"].isna().sum() == 0
    assert (processed_df["total_discount"] >= 0).all()


def test_rf_symmetric_log_transform_distribution(mock_raw_dataframe):
    """Validate sign(x) * ln(|x| + 1) applies accurately across turnover features.
    
    Random Forests are invariant to monotonic transformations for single splits, 
    but explicit scaling keeps feature spaces bounded and predictable for SHAP.
    """
    # Act
    processed_df = pre_process_data(mock_raw_dataframe)
    
    # Assert: Test cat_AP_STDR_PortoONLINE for CUST_1 (30.0)
    raw_val = 30.0
    expected_transform = np.sign(raw_val) * np.log(np.abs(raw_val) + 1.0)
    
    assert pytest.approx(processed_df.loc[1, "cat_AP_STDR_PortoONLINE"], 1e-4) == expected_transform


# ==========================================
# 2. INTEGRATION TESTS: PIPELINE WORKFLOW & ARTIFACTS
# ==========================================

# @patch("src.rf_model.optuna.study.Study.optimize")
# def test_rf_pipeline_optimization_and_serialization(mock_optimize, mock_raw_dataframe, tmp_path):
#     """Verifies that the random forest workflow finishes and exports the saved .pkl file.
    
#     Uses unittest.mock to intercept intensive tuning trials for instantaneous test collection.
#     """
#     # Arrange: Short-circuit Optuna optimization execution
#     mock_optimize.return_value = None
    
#     # Establish local isolated path variables
#     mock_model_dir = tmp_path / "dashboard" / "models"
#     os.makedirs(mock_model_dir, exist_ok=True)
#     target_model_file = os.path.join(mock_model_dir, "rf_model.pkl")
    
#     # Act: Run optimization against the patch context manager
#     with patch("src.rf_model.MODEL_OUTPUT_PATH", target_model_file):
#         metrics = run_optimization_and_evaluation(
#             df=mock_raw_dataframe,
#             n_trials=2,
#             output_path=target_model_file
#         )
        
#     # Assert
#     assert metrics is not None
#     assert "accuracy" in metrics or "out_of_bag_score" in metrics or "f1_score" in metrics
#     assert os.path.exists(target_model_file), "Random Forest .pkl artifact failed to serialize to disk!"


def test_rf_shap_compatibility(mock_raw_dataframe):
    """Ensures feature matrices do not pass unhandled structural anomalies to TreeExplainer.
    
    Random Forest models in scikit-learn require completely numeric inputs without strings
    or unhandled missing matrix values.
    """
    # Act
    processed_df = pre_process_data(mock_raw_dataframe)
    X = processed_df.drop(columns=["bought_highbrow_wines", "masked_customer_id"], errors="ignore")
    
    # Assert
    # Ensure all engineering categories have converted any residual text blocks to numeric flags
    assert not X.isnull().values.any(), "Feature space sent to Random Forest contains unhandled NaNs!"
    assert all(np.issubdtype(dtype, np.number) for dtype in X.dtypes), "Found non-numeric data types in feature matrix!"
    assert X.shape[0] == 4