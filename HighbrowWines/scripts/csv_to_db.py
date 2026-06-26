"""CSV to SQLite Database Conversion Utility.

This script parses data from a source CSV file and streams it into a structured
SQLite database table using pandas.
"""

import os
import sqlite3
import pandas as pd

def get_io_paths() -> tuple[str, str]:
    """Generates the absolute file paths for the source CSV and target SQLite DB.

    Returns:
        tuple[str, str]: A pair containing (csv_path, db_path).
    """
    code_dir = os.path.dirname(__file__)
    csv_path = os.path.abspath(
        os.path.join(code_dir, "..", "data", "data_2016_new.csv")
    )
    db_path = os.path.abspath(os.path.join(code_dir, "..", "data", "data_2016_new.db"))
    return csv_path, db_path


def convert_csv_to_sql(
    csv_path: str, db_path: str, table_name: str = "highbrow"
) -> None:
    """Reads a CSV file and writes its contents to an SQLite database table.

    Args:
        csv_path (str): File path to the source CSV.
        db_path (str): File path where the SQLite DB should be created/updated.
        table_name (str): Name of the SQL table to generate. Defaults to 'highbrow'.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Source file missing. Could not find: {csv_path}")

    print(f"🔄 Reading data from: {csv_path}...")
    df = pd.read_csv(csv_path)

    print(f"🗄️ Writing {len(df):,} records into table '{table_name}'...")

    # Using 'with' acts as a context manager to handle opening and closing the connection cleanly
    with sqlite3.connect(db_path) as conn:
        df.to_sql(table_name, conn, if_exists="replace", index=False)


def main() -> None:
    """Orchestrates the data pipeline asset generation."""
    try:
        csv_path, db_path = get_io_paths()
        convert_csv_to_sql(csv_path, db_path, table_name="highbrow")
        print(f"✨ Success! Database saved at: {db_path}")

    except Exception as e:
        print(f"❌ Conversion failed: {e}")


if __name__ == "__main__":
    main()
