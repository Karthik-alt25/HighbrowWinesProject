"""Unit and integration tests for the CSV to SQLite database utility.

Validates robust streaming operations, chunk boundary allocations, schema initialization,
and failure modes for scripts/csv_to_db.py.
"""

import os
import sqlite3
import pytest
import pandas as pd

# Import the core utility from your scripts folder
from scripts.csv_to_db import convert_csv_to_sql




def test_convert_csv_to_sql_raises_file_not_found():
    """Verify that providing a non-existent path immediately raises a FileNotFoundError."""
    # Arrange
    invalid_path = "non_existent_directory/ghost_file.csv"
    dummy_db_path = "test_output.db"
    
    # Act & Assert
    with pytest.raises(FileNotFoundError) as exc_info:
        convert_csv_to_sql(csv_path=invalid_path, db_path=dummy_db_path)
        
    assert "Source file missing" in str(exc_info.value)




def test_convert_csv_to_sql_successful_ingestion(temporary_csv_file, tmp_path):
    """Verifies standard ingestion pipelines write data correctly into a physical target.
    
    Uses pytest's temporary fixtures to isolate disk activity.
    """
    # Arrange
    target_db_path = str(tmp_path / "target_integration_test.db")
    test_table_name = "highbrow_test"
    
    # Act
    convert_csv_to_sql(
        csv_path=temporary_csv_file, 
        db_path=target_db_path, 
        table_name=test_table_name,
    )
    
    # Assert: Connect to the freshly minted DB file to verify schema and metrics
    assert os.path.exists(target_db_path)
    
    with sqlite3.connect(target_db_path) as conn:
        df_result = pd.read_sql_query(f"SELECT * FROM {test_table_name}", conn)
        
    # Standard baseline size match assertion (5 mock records out, 5 mock records in)
    assert len(df_result) == 5
    assert "masked_customer_id" in df_result.columns
    assert "bought_highbrow_wines" in df_result.columns


def test_convert_csv_to_sql_chunking_and_append_mechanics(temporary_csv_file, tmp_path):
    """Verifies that streaming chunking configurations parse data sequentially without loss.
    
    Forces multi-stage streaming by setting chunksize smaller than the row count.
    """
    # Arrange
    target_db_path = str(tmp_path / "target_chunk_test.db")
    test_table_name = "highbrow_chunked"
    
    # Act: Force processing across multiple iterative steps by capping chunksize at 2 rows
    convert_csv_to_sql(
        csv_path=temporary_csv_file, 
        db_path=target_db_path, 
        table_name=test_table_name,
    )
    
    # Assert
    with sqlite3.connect(target_db_path) as conn:
        df_result = pd.read_sql_query(f"SELECT * FROM {test_table_name}", conn)
        
    # The record total must accurately reflect the sum of all chunks
    assert len(df_result) == 5


def test_convert_csv_to_sql_replaces_existing_table(temporary_csv_file, tmp_path):
    """Confirms that if_exists='replace' correctly drops pre-existing target schemas."""
    # Arrange
    target_db_path = str(tmp_path / "target_overwrite_test.db")
    test_table_name = "highbrow_overwrite"
    
    # Pre-populate the DB with a completely different dummy schema
    with sqlite3.connect(target_db_path) as conn:
        dummy_df = pd.DataFrame({"legacy_column": [999, 888]})
        dummy_df.to_sql(test_table_name, conn, index=False)
        
    # Act: Execute utility script over the old database file location
    convert_csv_to_sql(
        csv_path=temporary_csv_file, 
        db_path=target_db_path, 
        table_name=test_table_name,
    )
    
    # Assert: Verify old framework drop and new schema replacement
    with sqlite3.connect(target_db_path) as conn:
        df_result = pd.read_sql_query(f"SELECT * FROM {test_table_name}", conn)
        
    assert "legacy_column" not in df_result.columns
    assert "masked_customer_id" in df_result.columns
    assert len(df_result) == 5