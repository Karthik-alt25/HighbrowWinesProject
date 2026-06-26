"""Shared testing fixtures for the Highbrow Wines test suite.

This module provides reproducible, isolated data fixtures and in-memory database
connections to validate ETL utilities and feature preprocessing logic.
"""

import sqlite3
import random
import pytest
import numpy as np
import pandas as pd


@pytest.fixture(scope="function")
def mock_raw_dataframe() -> pd.DataFrame:
    """Generates an exact, 100-row synthetic dataset mirroring the production database schema.

    Includes all macro, categorical, behavioral, and demographic variables to
    ensure absolute testing parity with the production database layout.
    """
    # Establish local seed scopes to guarantee test determinism
    np.random.seed(42)
    random.seed(42)
    
    n_rows = 100

    # 1. Base Core Identifiers and Demographics
    data = {
        "masked_customer_id": [f"CUST_{i}" for i in range(n_rows)],
        "jaar": [2016] * n_rows,
        "HOUSEHOLDTYPOLOGY": [
            random.choice(["Single", "Family with Kids", "Couples", "Unknown"]) 
            for _ in range(n_rows)
        ],
        "Collishop_customer": [random.choice(["Yes", "No"]) for _ in range(n_rows)],
    }

    # 2. Transactional & Behavioral Baseline KPI Fields
    data.update({
        "total_discount": np.round(np.random.uniform(-50.0, 0.0, n_rows), 2),
        "rev_ticket": np.round(np.random.uniform(10.0, 500.0, n_rows), 2),
        "prod_ticket": np.round(np.random.uniform(1.0, 100.0, n_rows), 0),
        "n_cogo": np.random.randint(0, 20, n_rows),
        "cogo_rev": np.round(np.random.uniform(0.0, 1500.0, n_rows), 2),
        "price_sens_colr": np.round(np.random.uniform(0.0, 5.0, n_rows), 1),
    })

    # 3. Share of Wallet (SOW) Metrics (Handling Sparse Missing States)
    data.update({
        "SOW_type_colr": [
            random.choice(["Outlier_freq", "Normal", "Outlier_om", None]) 
            for _ in range(n_rows)
        ],
        "SOW_colr": [
            random.choice([str(round(random.uniform(10.0, 95.0), 1)), None]) 
            for _ in range(n_rows)
        ],
    })

    # 4. The 34 Granular Category Turnover Fields (Modeled with Gamma to mimic skew)
    categories = [
        "cat_AP_STDR_PortoONLINE", "cat_AP_STDR_WhiskyONLINE", "cat_Babyluiers",
        "cat_Ber_Ger_DVPortioneerbaar", "cat_Ber_Ger_VersMaaltijdsalades",
        "cat_Bier_Genietbieren", "cat_Bloemen", "cat_Bot_Mar_Boter",
        "cat_BroodKorthoudbaar", "cat_Chips", "cat_ColruytMobile_Toestellen",
        "cat_DeegDV", "cat_EleKtroKeuken", "cat_Houtpelletskolen_briketten",
        "cat_Incontinentie_luiers", "cat_KaasSeizoenskazen", "cat_Kauwgum",
        "cat_KoudeSauzen", "cat_MelkKarnemelk", "cat_Notengedroogdfruit_groenten",
        "cat_Ontbijtgranen_Volwassenen", "cat_ParfumerieEHBO", "cat_Tapas",
        "cat_Textiel_Bedlinnen", "cat_Textiel_Herenondergoed", "cat_Textiel_Pantys",
        "cat_VNCBGBereidegerechten", "cat_VNCBerBurgers", "cat_VNCCharBHWildpasteien",
        "cat_VNCFSalades", "cat_VNCGevgeheel", "cat_VNCKalfStoofvlees",
        "cat_VNCLamSnedenkoteletsteak", "cat_VNCRest", "cat_VNCVarkenRest",
        "cat_VNCWildSteak", "cat_VerseKaasFruitkazen", "cat_VisGerookt",
        "cat_VisVerseSchelpdieren", "cat_Wijn_Stillewijnen_RAYON",
        "cat_Zomerspeelgoed", "cat_bbqfoodevent", "cat_nfokay"
    ]
    
    for cat in categories:
        # Generate raw turnover value, introducing structural sparsity (approx 40% zero vectors)
        raw_turnover = np.random.gamma(shape=2.0, scale=15.0, size=n_rows)
        zero_mask = np.random.binomial(1, 0.4, n_rows)
        data[cat] = np.round(raw_turnover * (1 - zero_mask), 2)

    # 5. Target Variables (Injecting trailing missing entries for ETL drop verification)
    targets = [random.choice([1, 0]) for _ in range(n_rows - 5)] + [None] * 5
    data["bought_highbrow_wines"] = targets

    return pd.DataFrame(data)


@pytest.fixture(scope="function")
def mock_sqlite_db(mock_raw_dataframe: pd.DataFrame):
    """Establishes an isolated, in-memory SQLite database pre-populated with data.

    Yields a connection object and automatically tears it down after tests run.
    """
    conn = sqlite3.connect(":memory:")
    mock_raw_dataframe.to_sql("highbrow", conn, index=False, if_exists="replace")
    yield conn
    conn.close()


@pytest.fixture(scope="function")
def temporary_csv_file(tmp_path, mock_raw_dataframe: pd.DataFrame) -> str:
    """Creates a temporary concrete CSV file using pytest's tmp_path.

    Returns the absolute string path to the file. Used to test streaming chunk file reads safely.
    """
    csv_file_path = tmp_path / "test_data_extract.csv"
    mock_raw_dataframe.to_csv(csv_file_path, index=False)
    return str(csv_file_path)