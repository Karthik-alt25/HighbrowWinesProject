import logging
from typing import Dict, List
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# --- CONFIGURATION BLOCKS ---
# These can be moved to an external config file (e.g., config.yaml) later
ENCODE_COLUMNS: List[str] = ["HOUSEHOLDTYPOLOGY", "Collishop_customer"]

COLUMNS_TO_DROP: List[str] = [
    "masked_customer_id",
    "jaar",
    "HOUSEHOLDTYPOLOGY",
    "Collishop_customer",
    "SOW_type_colr",
]

MACRO_MAPPINGS: Dict[str, List[str]] = {
    "macro_Daily_Groceries": [
        "cat_Bot_Mar_Boter",
        "cat_BroodKorthoudbaar",
        "cat_MelkKarnemelk",
    ],
    "macro_Alcohol_Total": [
        "cat_Bier_Genietbieren",
        "cat_AP_STDR_PortoONLINE",
        "cat_AP_STDR_WhiskyONLINE",
        "cat_Wijn_Stillewijnen_RAYON",
    ],
    "macro_Convenience_Food": [
        "cat_Ber_Ger_DVPortioneerbaar",
        "cat_Ber_Ger_VersMaaltijdsalades",
        "cat_VNCBGBereidegerechten",
        "cat_KoudeSauzen",
        "cat_Tapas",
    ],
    "macro_Butchery_Protein": [
        "cat_VNCBerBurgers",
        "cat_VNCGevgeheel",
        "cat_VNCKalfStoofvlees",
        "cat_VNCLamSnedenkoteletsteak",
        "cat_VNCVarkenRest",
        "cat_VNCWildSteak",
        "cat_VNCCharBHWildpasteien",
    ],
    "macro_Seafood": ["cat_VisGerookt", "cat_VisVerseSchelpdieren"],
    "macro_Snacks_and_Breakfast": [
        "cat_Chips",
        "cat_Kauwgum",
        "cat_Ontbijtgranen_Volwassenen",
        "cat_Notengedroogdfruit_groenten",
    ],
    "macro_Dairy_and_Baking": [
        "cat_KaasSeizoenskazen",
        "cat_VerseKaasFruitkazen",
        "cat_DeegDV",
    ],
    "macro_Textiles_Apparel": [
        "cat_Textiel_Bedlinnen",
        "cat_Textiel_Herenondergoed",
        "cat_Textiel_Pantys",
    ],
    "macro_Family_Hygiene": ["cat_Babyluiers", "cat_Incontinentie_luiers"],
    "macro_Home_and_Electronics": [
        "cat_ColruytMobile_Toestellen",
        "cat_EleKtroKeuken",
        "cat_Houtpelletskolen_briketten",
        "cat_nfokay",
    ],
    "macro_Seasonal_Leisure": [
        "cat_Bloemen",
        "cat_Zomerspeelgoed",
        "cat_bbqfoodevent",
        "cat_VNCRest",
    ],
}


def pre_process_data(
    df: pd.DataFrame, target_column: str = "bought_highbrow_wines"
) -> pd.DataFrame:
    """Cleans, encodes features, creates macro departments, and transforms features.

    Processing Steps:
        1. Encodes qualitative variables via LabelEncoding safely.
        2. Inverts financial discount signs so costs represent reductions uniformly.
        3. Type-casts category tags to float and fills missing entries with 0.
        4. Group-aggregates fine-grained categories into cross-functional 'macro'
        departments.
        5. Extracts structural outlier flags from Share of Wallet (SOW) fields.
        6. Imputes missing continuous SOW values with training-set medians.
        7. Strips non-predictive indexes and leaky time/id dimensions.
        8. Standardizes skewed distributions using a scale-invariant Symmetric
        Log transformation.
        9. Filters missing target arrays.

    Args:
        df (pd.DataFrame): Raw ingested DataFrame.
        target_column (str): Target column name to drop missing values from.

    Returns:
        pd.DataFrame: Fully pre-processed, clean modeling base.
    """
    logger.info(f"Starting data preprocessing. Initial shape: {df.shape}")
    df_proc = df.copy()

    # 1. Label Encoding for high-cardinality nominal fields
    for col in ENCODE_COLUMNS:
        if col in df_proc.columns:
            le = LabelEncoder()
            # Convert to string and handle missing values before encoding
            df_proc[col] = df_proc[col].fillna("UNKNOWN").astype(str)
            df_proc[f"encoded_{col}"] = le.fit_transform(df_proc[col])
            logger.info(f"Successfully encoded column: {col}")
        else:
            logger.warning(f"Encoding column '{col}' missing from input DataFrame.")

    # 2. Convert standard negative offsets to positive numeric magnitude
    if "total_discount" in df_proc.columns:
        df_proc["total_discount"] = df_proc["total_discount"] * -1
        logger.info("Inverted signs for 'total_discount'.")

    # 3. Ensure all native specific categories are numeric floats
    cat_cols = [col for col in df_proc.columns if col.startswith("cat_")]
    if cat_cols:
        df_proc[cat_cols] = (
            df_proc[cat_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        )
        logger.info(f"Cast and normalized {len(cat_cols)} 'cat_' columns.")

    # 4. Macro Departments Feature Engineering (Domain-driven clustering)
    for macro_name, columns in MACRO_MAPPINGS.items():
        existing_cols = [c for c in columns if c in df_proc.columns]
        if existing_cols:
            df_proc[macro_name] = df_proc[existing_cols].sum(axis=1)
        else:
            df_proc[macro_name] = 0.0  # Safe default if no columns found

    logger.info("Generated macro department aggregations.")

    # 5. Extract boolean flags from qualitative Share of Wallet (SOW) categories
    if "SOW_type_colr" in df_proc.columns:
        df_proc["is_outlier_freq"] = (
            df_proc["SOW_type_colr"].isin(["Outlier_freq"]).astype(int)
        )
        df_proc["is_outlier_om"] = (
            df_proc["SOW_type_colr"].isin(["Outlier_om"]).astype(int)
        )
        logger.info("Extracted SOW outlier flags.")

    # 6. Clean and impute continuous Share of Wallet numeric column
    if "SOW_colr" in df_proc.columns:
        df_proc["SOW_colr"] = pd.to_numeric(df_proc["SOW_colr"], errors="coerce")
        sow_median = df_proc["SOW_colr"].median()
        # Fallback to 0 if the entire column is NaN/empty during inference
        if pd.isna(sow_median):
            sow_median = 0.0
        df_proc["SOW_colr"] = df_proc["SOW_colr"].fillna(sow_median)
        logger.info("Imputed SOW continuous missing data.")

    # 7. Drop unique identifiers, redundant dimensions, and target-leaking artifacts
    df_dropped = df_proc.drop(
        columns=[c for c in COLUMNS_TO_DROP if c in df_proc.columns],
        errors="ignore",
    )

    # 8. Apply Symmetric Log Transformation: f(x) = sign(x) * log1p(|x|)
    target_cols = [
        col
        for col in df_dropped.columns
        if col.startswith("cat_") or col.startswith("macro_")
    ]
    if target_cols:
        # Vectorized application of symmetric log for superior execution speed
        vals = df_dropped[target_cols].to_numpy()
        df_dropped[target_cols] = np.sign(vals) * np.log1p(np.abs(vals))
        logger.info(
            f"Applied Symmetric Log Transformation to {len(target_cols)} features."
        )

    # 9. Isolate rows with a valid target class
    if target_column in df_dropped.columns:
        df_clean = df_dropped.dropna(subset=[target_column])
        logger.info(
            f"Dropped rows with missing targets. Rows remaining: {df_clean.shape[0]}"
        )
    else:
        logger.error(f"Target column '{target_column}' not found. No rows dropped.")
        df_clean = df_dropped

    logger.info(f"Preprocessing completed. Final shape: {df_clean.shape}")
    return df_clean
