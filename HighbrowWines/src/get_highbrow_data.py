import logging
import os
import sqlite3
import sys
import pandas as pd

# Configure logging for production visibility
logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s [%(name)s.%(funcName)s:%(lineno)d] %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def extract_data(db_relative_path: str) -> pd.DataFrame:
    """Connects to a local SQLite database and extracts raw customer records.

    This function safely resolves absolute paths relative to the executing script
    or current working directory, establishes a secure context-managed connection,
    and pulls the entire `highbrow` table into a Pandas DataFrame.

    Args:
        db_relative_path (str): The relative path from the script execution
            context to the target `.db` file.

    Returns:
        pd.DataFrame: A DataFrame containing all rows and columns from the
            'highbrow' source table.

    Raises:
        FileNotFoundError: If the resolved absolute path to the database
            file does not exist.
        sqlite3.Error: If a database-level error occurs during connection
            or query execution.
        pd.errors.DatabaseError: If Pandas fails to execute the SQL query
            or map the schema.
    """
    # Robustly determine the base directory across different execution contexts
    try:
        # Works perfectly if executed as a standard script/module
        base_dir = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        # Fallback for interactive environments (e.g., Jupyter, IPython, exec)
        base_dir = os.path.abspath(os.getcwd())

    db_path = os.path.normpath(os.path.join(base_dir, db_relative_path))

    if not os.path.exists(db_path):
        logger.error(f"Database verification failed. Path not found: {db_path}")
        raise FileNotFoundError(f"Database file not found at: {db_path}")

    logger.info(f"Establishing connection to database at: {db_path}")

    try:
        with sqlite3.connect(db_path) as conn:
            # Using read_sql to load the targeted table
            df = pd.read_sql("SELECT * FROM highbrow;", conn)

        logger.info(
            f"Successfully extracted data. Shape: {df.shape[0]} rows, {df.shape[1]} columns."
        )
        return df

    except (sqlite3.Error, pd.errors.DatabaseError) as err:
        logger.critical(
            f"Database extraction failed for path '{db_path}'. Error details: {err}"
        )
        raise
