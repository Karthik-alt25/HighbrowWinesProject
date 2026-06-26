"""Unit and integration tests for the linear model pipeline.

Validates row-dropping data cleaning, symmetric log transformations, SHAP 
background matrix structural integrity, and class stratification downsampling.
"""

import os
from unittest.mock import patch
import pytest
import pandas as pd
import numpy as np
import optuna

from sklearn.model_selection import train_test_split
from src.linear_model import get_stratified_sample, run_optimization_and_evaluation
from src.preprocess_highbrow_data import pre_process_data


def test_linear_preprocessing_cleans_target_and_discounts(mock_raw_dataframe):
    """Ensure rows containing missing target rows are removed and discounts are inverted."""
    # Act
    processed_df = pre_process_data(mock_raw_dataframe)
    
    # Assert: Dynamically check that exactly 5 rows with None targets were dropped
    expected_length = len(mock_raw_dataframe) - 5
    assert len(processed_df) == expected_length
    assert processed_df["bought_highbrow_wines"].isna().sum() == 0
    assert (processed_df["total_discount"] >= 0).all()


def test_linear_symmetric_log_transform_accuracy(mock_raw_dataframe):
    """Validate sign(x) * ln(|x| + 1) math applies accurately across skewed turn-over features."""
    # Act
    processed_df = pre_process_data(mock_raw_dataframe)
    
    # Assert: Dynamically pull the raw value from row 0 to test transformation accuracy
    raw_val = mock_raw_dataframe.loc[0, "cat_Bier_Genietbieren"]
    expected_transform = np.sign(raw_val) * np.log(np.abs(raw_val) + 1.0)
    
    assert pytest.approx(processed_df.loc[0, "cat_Bier_Genietbieren"], 1e-4) == expected_transform


def test_linear_shap_background_matrix_alignment(mock_raw_dataframe):
    """Verifies that the feature matrix layout matches requirements for LinearExplainer."""
    # Act
    processed_df = pre_process_data(mock_raw_dataframe)
    X = processed_df.drop(columns=["bought_highbrow_wines", "masked_customer_id"], errors="ignore")
    
    # Assert
    assert not np.isinf(X.values).any(), "Preprocessed dataset contains invalid infinite values!"
    assert not X.isnull().values.any(), "Preprocessed feature space contains unhandled NaNs!"
    
    # Dynamically match the shape of the cleaned dataframe
    assert X.shape[0] == len(processed_df)
    assert "total_discount" in X.columns


def test_get_stratified_sample_balancing_mechanics(mock_raw_dataframe):
    """Verifies that downsampling creates perfectly balanced class distributions."""
    # Arrange
    processed_df = pre_process_data(mock_raw_dataframe)
    X = processed_df.drop(columns=["bought_highbrow_wines", "masked_customer_id"], errors="ignore")
    y = processed_df["bought_highbrow_wines"].astype(int)
    
    # Act: Request exactly 5 samples per class target label
    sampled_X = get_stratified_sample(X, y, n_per_class=5)
    sampled_y = y.loc[sampled_X.index]
    
    # Assert
    assert len(sampled_X) == 10, "Should return exactly 10 rows (5 per binary class)"
    assert (sampled_y.value_counts() == 5).all(), "Classes are not perfectly balanced!"

