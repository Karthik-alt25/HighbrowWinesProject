#!/usr/bin/env python
# coding: utf-8

# Highbrow Wines

# In[ ]:


import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
import sqlite3
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import RobustScaler


# In[ ]:


code_dir = os.path.dirname(r"c:\Users\kkk9pxq\Downloads\HighbrowWines\src\analysis.py")
db_path = os.path.join(code_dir, "..", "data", "data_2016_new.db")

conn = sqlite3.connect(db_path)
print("Connected to database")

df_highbrow = pd.read_sql("SELECT * FROM highbrow", conn)
df_highbrow_processed = df_highbrow.copy()


# Data Pre-Processing 

# Label Encoding for HOUSEHOLDTYPOLOGY and Collishop_customer

# In[ ]:


le = LabelEncoder()
df_highbrow_processed["encoded_HOUSEHOLDTYPOLOGY"] = le.fit_transform(
    df_highbrow_processed["HOUSEHOLDTYPOLOGY"]
)

# 2. Create the associated list of labels and values
label_mapping = [f"{label} --> {index}" for index, label in enumerate(le.classes_)]

# Print the mapping list
print(label_mapping)

# Shift everything down so '!' becomes NaN, and valid classes start at 0
# # 1 -> 0, 2 -> 1, ..., 11 -> 10
# df_highbrow_processed['HOUSEHOLDTYPOLOGY'] = df_highbrow_processed['HOUSEHOLDTYPOLOGY'].replace(0, np.nan) - 1


# In[ ]:


le = LabelEncoder()
df_highbrow_processed["encoded_Collishop_customer"] = le.fit_transform(
    df_highbrow_processed["Collishop_customer"]
)

# 2. Create the associated list of labels and values
label_mapping = [f"{label} --> {index}" for index, label in enumerate(le.classes_)]

# Print the mapping list
print(label_mapping)


# Flipping discount sign

# In[ ]:


df_highbrow_processed["total_discount"] = df_highbrow_processed["total_discount"] * -1


# In[ ]:


# Ensure all cat_ columns are numeric floats
cat_cols = [col for col in df_highbrow_processed.columns if col.startswith("cat_")]
for col in cat_cols:
    df_highbrow_processed[col] = (
        pd.to_numeric(df_highbrow_processed[col], errors="coerce")
        .fillna(0)
        .astype(float)
    )

# Map our new macro departments
macro_mappings = {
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

# Create the new aggregated features
for macro_name, columns in macro_mappings.items():
    # Only aggregate columns that actually exist in your dataframe
    existing_cols = [c for c in columns if c in df_highbrow_processed.columns]
    if existing_cols:
        df_highbrow_processed[macro_name] = df_highbrow_processed[existing_cols].sum(
            axis=1
        )


# In[ ]:


# Extract the outlier signals before dropping the column
df_highbrow_processed["is_outlier_freq"] = (
    df_highbrow_processed["SOW_type_colr"].isin(["Outlier_freq"]).astype(int)
)
df_highbrow_processed["is_outlier_om"] = (
    df_highbrow_processed["SOW_type_colr"].isin(["Outlier_om"]).astype(int)
)

# Clean up the continuous SOW column so it's strictly numeric
df_highbrow_processed["SOW_colr"] = pd.to_numeric(
    df_highbrow_processed["SOW_colr"], errors="coerce"
).fillna(df_highbrow_processed["SOW_colr"].median())


# In[ ]:


columns_to_drop = [
    "masked_customer_id",  # Drop: Unique identifier (causes overfitting)
    "jaar",  # Drop: Only AFTER using it to create a time-based train/test split
    "HOUSEHOLDTYPOLOGY",  # Drop: Superfluous now that you have 'encoded_HOUSEHOLDTYPOLOGY'
    "Collishop_customer",  # Drop: Superfluous now that you have 'encoded_Collishop_customer'
    "SOW_type_colr",  # Drop: Superfluous AFTER extracting outlier flags
]

df_highbrow_droped = df_highbrow_processed.drop(columns=columns_to_drop)


# Symmetric Log Transformation

# In[ ]:


target_cols = [
    col
    for col in df_highbrow_droped.columns
    if col.startswith("cat_") or col.startswith("macro_")
]

# 2. Apply the symmetric log transformation in-place (or create new columns)
for col in target_cols:
    df_highbrow_droped[col] = np.sign(df_highbrow_droped[col]) * np.log1p(
        np.abs(df_highbrow_droped[col])
    )


# Train and test split

# In[ ]:


df_highbrow_clean = df_highbrow_droped.dropna(subset=["bought_highbrow_wines"])


# In[ ]:


from sklearn.model_selection import train_test_split, StratifiedKFold
import numpy as np

# 1. Separate your features (X) and target (y)
X = df_highbrow_clean.drop(columns=["bought_highbrow_wines"])
y = df_highbrow_clean["bought_highbrow_wines"]

# 2. Perform the initial 80/20 Stratified Train/Test split
# 'stratify=y' ensures both train and test sets have the same 95/5 target balance
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


# Linear Model

# In[ ]:


from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, average_precision_score, log_loss
import pandas as pd

# 1. Build the pipeline to ensure ZERO data leakage
# The scaler will ONLY compute mean/std on the training folds/sets
linear_pipeline = Pipeline(
    [
        ("scaler", StandardScaler()),
        (
            "classifier",
            LogisticRegression(
                class_weight="balanced",  # Force it to pay attention to the 5% minority class
                max_iter=1000,
                random_state=42,
            ),
        ),
    ]
)

# 2. Evaluate using Stratified 5-Fold Cross-Validation (Train Performance Profile)
print("--- 5-FOLD CROSS-VALIDATION TRAINING PERFORMANCE ---")
cv_pr_aucs = []

for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train), 1):
    X_fold_train, X_fold_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
    y_fold_train, y_fold_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

    # Fit the pipeline on this fold's training data only
    linear_pipeline.fit(X_fold_train, y_fold_train)

    # Predict probabilities for the validation fold
    val_probs = linear_pipeline.predict_proba(X_fold_val)[:, 1]

    # Calculate Precision-Recall AUC (Average Precision)
    fold_pr_auc = average_precision_score(y_fold_val, val_probs)
    cv_pr_aucs.append(fold_pr_auc)
    print(f"  Fold {fold} PR-AUC (Validation): {fold_pr_auc:.4f}")

print(f"--> Mean CV PR-AUC: {np.mean(cv_pr_aucs):.4f} (+/- {np.std(cv_pr_aucs):.4f})\n")

# 3. Final Fit on Whole Train Set & Evaluate on the Untouched Test Set
linear_pipeline.fit(X_train, y_train)

# Generate predictions
y_train_pred = linear_pipeline.predict(X_train)
y_test_pred = linear_pipeline.predict(X_test)
y_test_probs = linear_pipeline.predict_proba(X_test)[:, 1]

# 4. Print the Reports
print("=" * 60)
print("TRAIN SET CLASSIFICATION REPORT (Linear Model)")
print("=" * 60)
print(classification_report(y_train, y_train_pred))

print("=" * 60)
print("TEST SET CLASSIFICATION REPORT (Linear Model)")
print("=" * 60)
print(classification_report(y_test, y_test_pred))

# 3. Calculate and append LogLoss dynamically
# Note: Pass the full probability array (both columns) or just the positive class
test_logloss = log_loss(y_test, y_test_probs)

print("=" * 60)
print(f"OVERALL TRACKING METRICS")
print("=" * 60)
print(f"LogLoss Score: {test_logloss:.4f}")

final_test_pr_auc = average_precision_score(y_test, y_test_probs)
print(f"Final Test Set PR-AUC: {final_test_pr_auc:.4f}")


# saving linear model

# In[ ]:


import joblib
import shap
from sklearn.metrics import classification_report

# --- Step 1: Ensure the Target Directory Exists ---
# Since you are in 'src', we go up one level and into 'dashboard/models'
output_dir = os.path.join("..", "dashboard", "models")
os.makedirs(output_dir, exist_ok=True)

model_prefix = "linear"

print(f"Saving files to: {os.path.abspath(output_dir)}\n")

# ==========================================
# 1. SAVE THE BRAIN (The Full Pipeline)
# ==========================================
model_path = os.path.join(output_dir, f"{model_prefix}_model.pkl")
joblib.dump(linear_pipeline, model_path)
print(f"[✓] Saved Brain: {model_path}")


# ==========================================
# 2 & 3. SAVE CLASSIFICATION REPORTS
# ==========================================
# We parse the classification reports into dictionaries so Streamlit can format them nicely
train_report_dict = classification_report(y_train, y_train_pred, output_dict=True)
test_report_dict = classification_report(y_test, y_test_pred, output_dict=True)

# Add custom tracking metrics (LogLoss and PR-AUC) directly to the test report dictionary
test_report_dict["global_tracking"] = {
    "log_loss": float(test_logloss),
    "pr_auc": float(final_test_pr_auc),
    "mean_cv_pr_auc": float(np.mean(cv_pr_aucs)),
}

joblib.dump(
    train_report_dict, os.path.join(output_dir, f"{model_prefix}_train_report.pkl")
)
joblib.dump(
    test_report_dict, os.path.join(output_dir, f"{model_prefix}_test_report.pkl")
)
print("[✓] Saved Train & Test Reports (.pkl)")


# ==========================================
# 4. SAVE FEATURE IMPORTANCE PLOT
# ==========================================
# Extract coefficients from the linear model inside the pipeline
coefs = linear_pipeline.named_steps["classifier"].coef_[0]
features = X_train.columns

# Pair them up and sort
feat_imp_df = pd.DataFrame({"Feature": features, "Coefficient": coefs})
feat_imp_df["Abs_Coefficient"] = feat_imp_df["Coefficient"].abs()
feat_imp_df = feat_imp_df.sort_values(by="Abs_Coefficient", ascending=True).tail(
    15
)  # Top 15 features

fig, ax = plt.subplots(figsize=(10, 6))
colors = ["#1f77b4" if c >= 0 else "#d62728" for c in feat_imp_df["Coefficient"]]
ax.barh(feat_imp_df["Feature"], feat_imp_df["Coefficient"], color=colors)
ax.set_title("Linear Model - Top Feature Coefficients (Directional)")
ax.set_xlabel("Coefficient Value")
plt.tight_layout()

feat_imp_path = os.path.join(output_dir, f"{model_prefix}_feature_importance.png")
plt.savefig(feat_imp_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"[✓] Saved Feature Importance Plot: {feat_imp_path}")


# ==========================================
# 5. SAVE SHAP SUMMARY PLOT
# ==========================================
# For linear models, we use LinearExplainer. We must transform the data through the scaler first.
scaled_X_test = linear_pipeline.named_steps["scaler"].transform(X_test)
explainer = shap.LinearExplainer(
    linear_pipeline.named_steps["classifier"], scaled_X_test
)
shap_values = explainer(scaled_X_test)

fig, ax = plt.subplots(figsize=(10, 6))
# Map the feature names back for visualization clarity
shap.summary_plot(shap_values, scaled_X_test, feature_names=X_test.columns, show=False)
plt.title("Linear Model - SHAP Summary Plot", fontsize=14, pad=20)
plt.tight_layout()

shap_path = os.path.join(output_dir, f"{model_prefix}_shap_summary.png")
plt.savefig(shap_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"[✓] Saved SHAP Summary Plot: {shap_path}")


# ==========================================
# 6. SAVE LIFT / GAIN CHART
# ==========================================
# Sort targets by their predicted probabilities in descending order
df_lift = pd.DataFrame({"y_true": y_test, "y_prob": y_test_probs})
df_lift = df_lift.sort_values(by="y_prob", ascending=False).reset_index(drop=True)

# Calculate cumulative stats
df_lift["percentage_data"] = (df_lift.index + 1) / len(df_lift) * 100
df_lift["cumulative_positives"] = df_lift["y_true"].cumsum()
total_positives = df_lift["y_true"].sum()
df_lift["cumulative_gain"] = (df_lift["cumulative_positives"] / total_positives) * 100

# Baseline random model
df_lift["baseline"] = df_lift["percentage_data"]
# Lift is Gain divided by the baseline data percentage
df_lift["lift"] = df_lift["cumulative_gain"] / df_lift["percentage_data"]

# Plotting both side-by-side in a single image asset
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Cumulative Gain Chart
ax1.plot(
    df_lift["percentage_data"],
    df_lift["cumulative_gain"],
    label="Linear Model",
    color="darkorange",
    lw=2,
)
ax1.plot(
    df_lift["percentage_data"],
    df_lift["baseline"],
    label="Random Guess",
    color="navy",
    linestyle="--",
)
ax1.set_xlabel("% of Sample Tested")
ax1.set_ylabel("% of Total Positive Targets Found")
ax1.set_title("Cumulative Gains Chart")
ax1.legend(loc="lower right")
ax1.grid(True, alpha=0.3)

# Lift Chart
ax2.plot(
    df_lift["percentage_data"],
    df_lift["lift"],
    label="Linear Model",
    color="darkorange",
    lw=2,
)
ax2.axhline(y=1, label="Random Guess", color="navy", linestyle="--")
ax2.set_xlabel("% of Sample Tested")
ax2.set_ylabel("Lift Multiplier")
ax2.set_title("Lift Chart")
ax2.legend(loc="upper right")
ax2.grid(True, alpha=0.3)

plt.tight_layout()
lift_gain_path = os.path.join(output_dir, f"{model_prefix}_lift_gain.png")
plt.savefig(lift_gain_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"[✓] Saved Lift/Gain Chart: {lift_gain_path}")
print("\n All assets exported successfully!")


# In[ ]:


from sklearn.metrics import accuracy_score, f1_score

# --- Step 1: Ensure the Target Directory Exists ---
# Since you are in 'src', we go up one level and into 'dashboard/models'
output_dir = os.path.join("..", "dashboard", "models")
os.makedirs(output_dir, exist_ok=True)

model_prefix = "linear"

print(f"Saving files to: {os.path.abspath(output_dir)}\n")

# ==========================================
# 7. SAVE THRESHOLD CUTOFF ANALYSIS DATA (Linear Model)
# ==========================================
print("Generating Threshold Cutoff Analysis Strategy (Linear Model)...")
thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
business_rows = []

for t in thresholds:
    # Generate binary predictions based on the moving decision threshold
    preds = (y_test_probs >= t).astype(int)

    # Calculate strategic confusion matrix components
    tp = np.sum((preds == 1) & (y_test == 1))
    fp = np.sum((preds == 1) & (y_test == 0))
    fn = np.sum((preds == 0) & (y_test == 1))

    # Calculate performance metrics
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds)

    # Store raw numeric values so Streamlit can chart them natively
    business_rows.append(
        {
            "Cutoff Threshold": t,
            "Recall (Buyers Caught)": float(recall),
            "Precision (Conversion Rate)": float(precision),
            "Accuracy": float(acc),
            "F1-Score": float(f1),
            "Total Coupons Sent": int(tp + fp),
            "Wasted Coupons": int(fp),
        }
    )

# Create DataFrame and export
df_linear_business = pd.DataFrame(business_rows)
cutoff_path = os.path.join(output_dir, f"{model_prefix}_cutoff_analysis.csv")
df_linear_business.to_csv(cutoff_path, index=False)

print(f"[✓] Saved Linear Threshold Cutoff Strategy Data: {cutoff_path}")
print(f"\n[SUCCESS] All 7 Linear model assets exported flawlessly!")


# In[ ]:


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

feature_names = linear_pipeline.named_steps["scaler"].get_feature_names_out(
    X_train.columns
)

coefficients = linear_pipeline.named_steps["classifier"].coef_[0]


importance_df = pd.DataFrame(
    {
        "Feature": feature_names,
        "Coefficient": coefficients,
        "Absolute_Coefficient": np.abs(coefficients),  # Used to sort by total impact
    }
)

# 4. Sort by absolute impact and take the top 25 features for readability
top_features = importance_df.sort_values(
    by="Absolute_Coefficient", ascending=False
).head(15)

# 5. Plot using Matplotlib
plt.figure(figsize=(10, 8))

# Color-code bars: Blue for positive impact, Red for negative impact
colors = ["#1f77b4" if coef > 0 else "#d62728" for coef in top_features["Coefficient"]]

# Plot horizontal bars
bars = plt.barh(
    top_features["Feature"],
    top_features["Coefficient"],
    color=colors,
    edgecolor="black",
    alpha=0.8,
)

# Add a vertical line at 0 for reference
plt.axvline(x=0, color="black", linestyle="--", linewidth=1)

# Formatting charts beautifully
plt.title(
    "Top 15 Feature Importance (Logistic Regression Coefficients)",
    fontsize=14,
    pad=15,
    fontweight="bold",
)
plt.xlabel(
    "Coefficient Weight (Impact on Odds of Buying Wine)", fontsize=12, labelpad=10
)
plt.ylabel("Features", fontsize=12)
plt.gca().invert_yaxis()  # Put the most important feature at the very top
plt.grid(axis="x", linestyle=":", alpha=0.6)

# Tight layout to avoid cutting off long feature names
plt.tight_layout()
plt.show()


# In[ ]:


import numpy as np
import pandas as pd

thresholds = np.arange(0.3, 1.0, 0.1)

# Lists to hold the metric calculations for each threshold row
table_data = []
total_actual_buyers = np.sum(y_test == 1)


for t in thresholds:
    # Convert probabilities to hard binary 1/0 decisions based on threshold
    y_pred_t = (y_test_probs >= t).astype(int)

    # Calculate True Positives (Buyers Caught) and False Positives (Wasted Coupons)
    tp = np.sum((y_pred_t == 1) & (y_test == 1))
    fp = np.sum((y_pred_t == 1) & (y_test == 0))

    # Calculate percentages and volumes
    recall_pct = (tp / total_actual_buyers) * 100 if total_actual_buyers > 0 else 0
    precision_pct = (tp / (tp + fp)) * 100 if (tp + fp) > 0 else 0
    total_sent = tp + fp

    # Append a dictionary for this threshold's row
    table_data.append(
        {
            "Cutoff Threshold": round(t, 1),
            "Recall (Buyers Caught %)": f"{recall_pct:.1f}%",
            "Precision (Conversion %)": f"{precision_pct:.1f}%",
            "Total Coupons Sent": int(total_sent),
            "Miscalculations (Wasted Coupons)": int(fp),
        }
    )

#  Convert the list of results into a clean Pandas DataFrame
business_matrix_df = pd.DataFrame(table_data)

business_matrix_df.set_index("Cutoff Threshold", inplace=True)
print(business_matrix_df.to_string())


# Tree Models

# In[ ]:


from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    average_precision_score,
)  # Added missing import

pipeline = Pipeline(
    [
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(random_state=42, class_weight="balanced")),
    ]
)

# Define the hyperparameter search space
param_distributions = {
    "rf__n_estimators": [100, 200, 300, 500],
    "rf__max_depth": [5, 10, 15, None],
    "rf__min_samples_split": [2, 5, 10, 15],
    "rf__min_samples_leaf": [1, 2, 4, 8],
    "rf__max_features": ["sqrt", "log2"],
}

# Setup RandomizedSearchCV
# CHANGED: 'scoring' updated to 'f1' to maximize minority class F1-score
random_search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_distributions,
    n_iter=10,
    scoring="f1",
    cv=skf,
    random_state=42,
    n_jobs=-1,
)

# Fit the model (This safely runs the internal stratified folds without leakage)
print("Running Hyperparameter Tuning via RandomizedSearchCV...")
random_search.fit(X_train, y_train)

# Extract the best estimator pipeline
best_pipeline = random_search.best_estimator_
print(f"Best Parameters Found: {random_search.best_params_}\n")

# ==========================================
# 3. PERFORMANCE EVALUATION FUNCTION
# ==========================================


def generate_performance_report(model, X_data, y_data, dataset_name="Dataset"):
    # Generate hard predictions and probability scores
    preds = model.predict(X_data)
    probs = model.predict_proba(X_data)[:, 1]

    print(f"==================================================")
    print(f" PERFORMANCE REPORT: {dataset_name.upper()}")
    print(f"==================================================")

    # Standard precision, recall, and f1-score
    print(classification_report(y_data, preds, digits=4))

    # Imbalance-specific metrics (ROC-AUC and PR-AUC)
    roc_auc = roc_auc_score(y_data, probs)
    pr_auc = average_precision_score(y_data, probs)

    print(f"ROC-AUC Score:         {roc_auc:.4f}")
    print(f"PR-AUC (Avg Precision): {pr_auc:.4f}\n")


# ==========================================
# 4. EXECUTE EVALUATION
# ==========================================
# Evaluate on Train Data (Best pipeline automatically refit on entire X_train)
generate_performance_report(
    best_pipeline, X_train, y_train, dataset_name="Train Data (Refit)"
)

# Evaluate on Test Data (Completely unseen, zero leakage)
generate_performance_report(
    best_pipeline, X_test, y_test, dataset_name="Test Data (Unseen)"
)


# In[ ]:


import joblib
import shap
from sklearn.metrics import classification_report, average_precision_score, log_loss

# --- Step 1: Ensure the Target Directory Exists ---
output_dir = os.path.join("..", "dashboard", "models")
os.makedirs(output_dir, exist_ok=True)

model_prefix = "tree"

print(f"Saving Tree model assets to: {os.path.abspath(output_dir)}\n")

# Extract final predictions and probabilities to prevent recomputing multiple times
y_train_pred = best_pipeline.predict(X_train)
y_test_pred = best_pipeline.predict(X_test)

y_train_probs = best_pipeline.predict_proba(X_train)[:, 1]
y_test_probs = best_pipeline.predict_proba(X_test)[:, 1]


# ==========================================
# 1. SAVE THE BRAIN (The Full Pipeline)
# ==========================================
model_path = os.path.join(output_dir, f"{model_prefix}_model.pkl")
joblib.dump(best_pipeline, model_path)
print(f"[✓] Saved Brain: {model_path}")


# ==========================================
# 2 & 3. SAVE CLASSIFICATION REPORTS
# ==========================================
train_report_dict = classification_report(y_train, y_train_pred, output_dict=True)
test_report_dict = classification_report(y_test, y_test_pred, output_dict=True)

# Calculate tracking metrics
test_logloss = log_loss(y_test, y_test_probs)
final_test_pr_auc = average_precision_score(y_test, y_test_probs)
# Pulling the best CV score stored during your RandomizedSearchCV grid run
mean_cv_f1 = random_search.best_score_

# Store inside the tracking dict (renamed mean_cv_pr_auc key dynamically to fit dashboard UI layout)
test_report_dict["global_tracking"] = {
    "log_loss": float(test_logloss),
    "pr_auc": float(final_test_pr_auc),
    "mean_cv_pr_auc": float(mean_cv_f1),  # Maps to the 3rd metric slot on your UI
}

joblib.dump(
    train_report_dict, os.path.join(output_dir, f"{model_prefix}_train_report.pkl")
)
joblib.dump(
    test_report_dict, os.path.join(output_dir, f"{model_prefix}_test_report.pkl")
)
print("[✓] Saved Train & Test Reports (.pkl)")


# ==========================================
# 4. SAVE FEATURE IMPORTANCE PLOT
# ==========================================
# Extract importances directly from the random forest step
importances = best_pipeline.named_steps["rf"].feature_importances_
features = X_train.columns

feat_imp_df = pd.DataFrame({"Feature": features, "Importance": importances})
# Sort and grab top 15 features
feat_imp_df = feat_imp_df.sort_values(by="Importance", ascending=True).tail(15)

fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(
    feat_imp_df["Feature"], feat_imp_df["Importance"], color="#2ca02c"
)  # Tree models green theme
ax.set_title("Random Forest - Top 15 Feature Importances")
ax.set_xlabel("Relative Gini Importance")
plt.tight_layout()

feat_imp_path = os.path.join(output_dir, f"{model_prefix}_feature_importance.png")
plt.savefig(feat_imp_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"[✓] Saved Feature Importance Plot: {feat_imp_path}")


# ==========================================
# 5. OPTIMIZED SAVE SHAP SUMMARY PLOT
# ==========================================
print("Extracting SHAP values (Optimized via Downsampling)...")
scaled_X_test = best_pipeline.named_steps["scaler"].transform(X_test)

# Convert to DataFrame to properly align feature names
scaled_X_test_df = pd.DataFrame(scaled_X_test, columns=X_test.columns)

# Strategy: Randomly sample 100 rows to ensure calculations finish in seconds
sample_size = min(100, len(scaled_X_test_df))
shap_sample = scaled_X_test_df.sample(n=sample_size, random_state=42)

# Initialize TreeExplainer
explainer = shap.TreeExplainer(best_pipeline.named_steps["rf"])

# Compute SHAP values on the sample subset only, bypassing additivity checks to maximize speed
shap_values = explainer.shap_values(shap_sample, check_additivity=False)

# Normalize structural formatting across different versions of the SHAP library
if isinstance(shap_values, list):
    shap_values_class1 = shap_values[1]
elif len(shap_values.shape) == 3:
    shap_values_class1 = shap_values[:, :, 1]
else:
    shap_values_class1 = shap_values

fig, ax = plt.subplots(figsize=(10, 6))
shap.summary_plot(shap_values_class1, shap_sample, show=False)
plt.title("Random Forest - SHAP Summary Plot (Sampled)", fontsize=14, pad=20)
plt.tight_layout()

shap_path = os.path.join(output_dir, f"{model_prefix}_shap_summary.png")
plt.savefig(shap_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"[✓] Saved SHAP Summary Plot: {shap_path}")


# ==========================================
# 6. SAVE LIFT / GAIN CHART
# ==========================================
df_lift = pd.DataFrame({"y_true": y_test, "y_prob": y_test_probs})
df_lift = df_lift.sort_values(by="y_prob", ascending=False).reset_index(drop=True)

df_lift["percentage_data"] = (df_lift.index + 1) / len(df_lift) * 100
df_lift["cumulative_positives"] = df_lift["y_true"].cumsum()
total_positives = df_lift["y_true"].sum()
df_lift["cumulative_gain"] = (df_lift["cumulative_positives"] / total_positives) * 100

df_lift["baseline"] = df_lift["percentage_data"]
df_lift["lift"] = df_lift["cumulative_gain"] / df_lift["percentage_data"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Cumulative Gain Chart
ax1.plot(
    df_lift["percentage_data"],
    df_lift["cumulative_gain"],
    label="Random Forest",
    color="green",
    lw=2,
)
ax1.plot(
    df_lift["percentage_data"],
    df_lift["baseline"],
    label="Random Guess",
    color="navy",
    linestyle="--",
)
ax1.set_xlabel("% of Sample Tested")
ax1.set_ylabel("% of Total Positive Targets Found")
ax1.set_title("Cumulative Gains Chart")
ax1.legend(loc="lower right")
ax1.grid(True, alpha=0.3)

# Lift Chart
ax2.plot(
    df_lift["percentage_data"],
    df_lift["lift"],
    label="Random Forest",
    color="green",
    lw=2,
)
ax2.axhline(y=1, label="Random Guess", color="navy", linestyle="--")
ax2.set_xlabel("% of Sample Tested")
ax2.set_ylabel("Lift Multiplier")
ax2.set_title("Lift Chart")
ax2.legend(loc="upper right")
ax2.grid(True, alpha=0.3)

plt.tight_layout()
lift_gain_path = os.path.join(output_dir, f"{model_prefix}_lift_gain.png")
plt.savefig(lift_gain_path, dpi=150, bbox_inches="tight")
plt.close()

print(f"[✓] Saved Lift/Gain Chart: {lift_gain_path}")
print(f"\n[SUCCESS] All 6 Tree model assets exported flawlessly!")


# In[ ]:


import joblib
import shap
from sklearn.metrics import classification_report, average_precision_score, log_loss

# --- Step 1: Ensure the Target Directory Exists ---
output_dir = os.path.join("..", "dashboard", "models")
os.makedirs(output_dir, exist_ok=True)

model_prefix = "tree"

print(f"Saving Tree model assets to: {os.path.abspath(output_dir)}\n")

# Extract final predictions and probabilities to prevent recomputing multiple times
y_train_pred = best_pipeline.predict(X_train)
y_test_pred = best_pipeline.predict(X_test)

y_train_probs = best_pipeline.predict_proba(X_train)[:, 1]
y_test_probs = best_pipeline.predict_proba(X_test)[:, 1]

# ==========================================
# 7. SAVE THRESHOLD CUTOFF ANALYSIS DATA (Tree Model)
# ==========================================
print("Generating Threshold Cutoff Analysis Strategy (Tree Model)...")
from sklearn.metrics import accuracy_score, f1_score

thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
business_rows = []

for t in thresholds:
    # Generate binary predictions based on the moving decision threshold
    preds = (y_test_probs >= t).astype(int)

    # Calculate strategic confusion matrix components
    tp = np.sum((preds == 1) & (y_test == 1))
    fp = np.sum((preds == 1) & (y_test == 0))
    fn = np.sum((preds == 0) & (y_test == 1))

    # Calculate performance metrics
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds)

    # Store raw numeric values so Streamlit can chart them natively
    business_rows.append(
        {
            "Cutoff Threshold": t,
            "Recall (Buyers Caught)": float(recall),
            "Precision (Conversion Rate)": float(precision),
            "Accuracy": float(acc),
            "F1-Score": float(f1),
            "Total Coupons Sent": int(tp + fp),
            "Wasted Coupons": int(fp),
        }
    )

# Create DataFrame and export
df_tree_business = pd.DataFrame(business_rows)
cutoff_path = os.path.join(output_dir, f"{model_prefix}_cutoff_analysis.csv")
df_tree_business.to_csv(cutoff_path, index=False)

print(f"[✓] Saved Tree Threshold Cutoff Strategy Data: {cutoff_path}")
print(f"\n[SUCCESS] All 7 Tree model assets exported flawlessly!")


# Boosting Models

# In[ ]:


import optuna
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from sklearn.metrics import average_precision_score, recall_score


# In[ ]:


optuna.logging.set_verbosity(optuna.logging.WARNING)


def objective(trial):
    # 1. Let Optuna choose which model architecture to test in this trial
    model_type = trial.suggest_categorical("model_type", ["xgboost", "lightgbm"])

    # 2. Shared & Model-Specific Hyperparameter Search Spaces
    if model_type == "xgboost":
        params = {
            "n_estimators": trial.suggest_int("xgb_n_estimators", 100, 800),
            "max_depth": trial.suggest_int("xgb_max_depth", 3, 10),
            "learning_rate": trial.suggest_float(
                "xgb_learning_rate", 0.01, 0.2, log=True
            ),
            "subsample": trial.suggest_float("xgb_subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("xgb_colsample_bytree", 0.6, 1.0),
            # 19.0 reflects your ~95/5 data imbalance ratio (152029 / 7967)
            "scale_pos_weight": trial.suggest_float("xgb_scale_pos_weight", 10.0, 25.0),
            "random_state": 42,
            "n_jobs": -1,
            "eval_metric": "logloss",
        }
        model = xgb.XGBClassifier(**params)

    else:  # lightgbm
        params = {
            "n_estimators": trial.suggest_int("lgb_n_estimators", 100, 800),
            "max_depth": trial.suggest_int("lgb_max_depth", 3, 10),
            "num_leaves": trial.suggest_int("lgb_num_leaves", 15, 127),
            "learning_rate": trial.suggest_float(
                "lgb_learning_rate", 0.01, 0.2, log=True
            ),
            "subsample": trial.suggest_float("lgb_subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("lgb_colsample_bytree", 0.6, 1.0),
            # scale_pos_weight works identically in LightGBM
            "scale_pos_weight": trial.suggest_float("lgb_scale_pos_weight", 10.0, 25.0),
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        }
        model = lgb.LGBMClassifier(**params)

    # 3. Stratified 5-Fold Evaluation Loop (Using your predefined 'skf' split object)
    cv_pr_aucs = []

    for train_idx, val_idx in skf.split(X_train, y_train):
        # Split features and target cleanly
        X_fold_train, X_fold_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_fold_train, y_fold_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

        model.fit(X_fold_train, y_fold_train)

        # Extract raw probability scores for the positive class (wine buyer)
        val_probs = model.predict_proba(X_fold_val)[:, 1]

        # Calculate validation PR-AUC score
        fold_pr_auc = average_precision_score(y_fold_val, val_probs)
        cv_pr_aucs.append(fold_pr_auc)

    # Return the mean cross-validation PR-AUC performance score to Optuna
    return np.mean(cv_pr_aucs)


# 4. Initialize and launch the Optuna Hyperparameter Optimization Study
study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=30)

# 5. Extract and print the crown-jewel parameters
print("=" * 60)
print(" TREE OPTIMIZATION COMPLETED ")
print("=" * 60)
print(f"Best Tree CV PR-AUC Score: {study.best_value:.4f}")
print(f"Winning Architecture: {study.best_params['model_type']}")
print("\nOptimal Parameters Found:")
for param, val in study.best_params.items():
    if param != "model_type":
        print(f"  --> {param}: {val}")


# In[ ]:


# 1. Extract Optuna's raw winning parameters
best_params = study.best_params.copy()
winning_architecture = best_params.pop(
    "model_type"
)  # Remove this key so it doesn't break initialization

# 2. Re-build a clean dictionary stripping out the 'xgb_' or 'lgb_' prefixes
clean_params = {}
prefix = "xgb_" if winning_architecture == "xgboost" else "lgb_"

for key, value in best_params.items():
    if key.startswith(prefix):
        clean_params[key.replace(prefix, "")] = value

# 3. Add back the essential fixed structural arguments
clean_params["random_state"] = 42
clean_params["n_jobs"] = -1

# 4. Instantiate the absolute best model container
if winning_architecture == "xgboost":
    import xgboost as xgb

    clean_params["eval_metric"] = "logloss"
    final_model = xgb.XGBClassifier(**clean_params)
else:
    import lightgbm as lgb

    clean_params["verbose"] = -1
    final_model = lgb.LGBMClassifier(**clean_params)

# 5. The Production Fit: Train on the ENTIRE training pool (No Folds)
print(f"Refitting the ultimate {winning_architecture} model on all training data...")
final_model.fit(X_train, y_train)

print("🏆 Final Model is now fully trained and ready for X_test deployment!")


# In[ ]:


# 1. Generate Predictions and Probabilities
# Train Set
y_train_pred = final_model.predict(X_train)
y_train_probs = final_model.predict_proba(X_train)

# Test Set (The blind deployment test)
y_test_pred = final_model.predict(X_test)
y_test_probs = final_model.predict_proba(X_test)

# 2. Print Classification Reports & Evaluation Metrics
print("=" * 60)
print("TRAIN SET CLASSIFICATION REPORT (Optimal LightGBM)")
print("=" * 60)
print(classification_report(y_train, y_train_pred))
print(f"Train Set LogLoss: {log_loss(y_train, y_train_probs):.4f}")
print(
    f"Train Set PR-AUC:  {average_precision_score(y_train, y_train_probs[:, 1]):.4f}\n"
)

print("=" * 60)
print("TEST SET CLASSIFICATION REPORT (Optimal LightGBM)")
print("=" * 60)
print(classification_report(y_test, y_test_pred))
print(f"Test Set LogLoss:  {log_loss(y_test, y_test_probs):.4f}")
print(f"Test Set PR-AUC:   {average_precision_score(y_test, y_test_probs[:, 1]):.4f}\n")

# 3. Extract and Plot Top 15 Feature Importances
# LightGBM default is 'split' (number of times a feature is used).
# We will use 'gain' here because it aligns better with total predictive power.
importances = final_model.booster_.feature_importance(importance_type="gain")
feature_names = X_train.columns

# Create DataFrame for clean sorting
feat_imp_df = (
    pd.DataFrame({"Feature": feature_names, "Importance": importances})
    .sort_values(by="Importance", ascending=False)
    .head(15)
)

# 4. Plot Horizontal Bar Chart using Matplotlib
plt.figure(figsize=(10, 6))
plt.barh(
    feat_imp_df["Feature"],
    feat_imp_df["Importance"],
    color="#006400",
    edgecolor="black",
    alpha=0.8,
)
plt.gca().invert_yaxis()  # Put the most important feature at the very top

# Chart Formatting
plt.title(
    "Top 15 Feature Importances (LightGBM Information Gain)",
    fontsize=14,
    pad=15,
    fontweight="bold",
)
plt.xlabel("Total Information Gain (Reduction in Loss)", fontsize=12, labelpad=10)
plt.ylabel("Features", fontsize=12)
plt.grid(axis="x", linestyle=":", alpha=0.6)
plt.tight_layout()
plt.show()


# In[ ]:


import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb

# 1. Re-instantiate the winning model architecture using your study's best parameters
best_params = study.best_params
winning_type = best_params["model_type"]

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

# 2. Generate clean, Out-of-Fold (OOF) validation probabilities
oof_probs = np.zeros(len(X_train))
for train_idx, val_idx in skf.split(X_train, y_train):
    X_fold_train, X_fold_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
    y_fold_train = y_train.iloc[train_idx]

    best_model.fit(X_fold_train, y_fold_train)
    oof_probs[val_idx] = best_model.predict_proba(X_fold_val)[:, 1]

# 3. Calculate business metrics across your specific thresholds
thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
business_rows = []

for t in thresholds:
    preds = (oof_probs >= t).astype(int)

    tp = np.sum((preds == 1) & (y_train == 1))
    fp = np.sum((preds == 1) & (y_train == 0))
    fn = np.sum((preds == 0) & (y_train == 1))

    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0

    business_rows.append(
        {
            "Cutoff Threshold": t,
            "Recall (Buyers Caught %)": f"{recall:.1%}",
            "Precision (Conversion %)": f"{precision:.1%}",
            "Total Coupons Sent": int(tp + fp),
            "Miscalculations (Wasted Coupons)": int(fp),
        }
    )

# 4. Create and display the final DataFrame
df_business = pd.DataFrame(business_rows)
df_business


# In[ ]:


import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from sklearn.metrics import accuracy_score, f1_score

# 1. Re-instantiate the winning model architecture using your study's best parameters
best_params = study.best_params
winning_type = best_params["model_type"]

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

# 2. Train on the entire training set and predict probabilities on the test set
best_model.fit(X_train, y_train)
test_probs = best_model.predict_proba(X_test)[:, 1]

# 3. Calculate business and classification metrics across specific thresholds
thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
business_rows = []

for t in thresholds:
    preds = (test_probs >= t).astype(int)

    # Calculate confusion matrix components
    tp = np.sum((preds == 1) & (y_test == 1))
    fp = np.sum((preds == 1) & (y_test == 0))
    fn = np.sum((preds == 0) & (y_test == 1))

    # Calculate performance metrics
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds)

    business_rows.append(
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

# 4. Create and display the final test performance DataFrame
df_business_test = pd.DataFrame(business_rows)
df_business_test


# Saving 6 files

# In[ ]:


import os
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
from sklearn.metrics import classification_report, average_precision_score, log_loss

# --- Step 1: Ensure the Target Directory Exists ---
output_dir = os.path.join("..", "dashboard", "models")
os.makedirs(output_dir, exist_ok=True)

model_prefix = "boosting"

print(
    f"Saving Boosting model ({winning_type}) assets to: {os.path.abspath(output_dir)}\n"
)

# Extract final predictions and probabilities to prevent recomputing multiple times
y_train_pred = best_model.predict(X_train)
y_test_pred = best_model.predict(X_test)

y_train_probs = best_model.predict_proba(X_train)[:, 1]
y_test_probs = test_probs  # Already computed in your previous cell


# ==========================================
# 1. SAVE THE BRAIN (The Full Pipeline / Model)
# ==========================================
model_path = os.path.join(output_dir, f"{model_prefix}_model.pkl")
joblib.dump(best_model, model_path)
print(f"[✓] Saved Brain: {model_path}")


# ==========================================
# 2 & 3. SAVE CLASSIFICATION REPORTS
# ==========================================
train_report_dict = classification_report(y_train, y_train_pred, output_dict=True)
test_report_dict = classification_report(y_test, y_test_pred, output_dict=True)

# Calculate tracking metrics
test_logloss = log_loss(y_test, y_test_probs)
final_test_pr_auc = average_precision_score(y_test, y_test_probs)

# Pulling the best objective value stored during your Optuna study run
mean_cv_metric = study.best_value

# Store inside the tracking dict
test_report_dict["global_tracking"] = {
    "log_loss": float(test_logloss),
    "pr_auc": float(final_test_pr_auc),
    "mean_cv_pr_auc": float(
        mean_cv_metric
    ),  # Maps to your 3rd metric slot on the Streamlit UI
}

joblib.dump(
    train_report_dict, os.path.join(output_dir, f"{model_prefix}_train_report.pkl")
)
joblib.dump(
    test_report_dict, os.path.join(output_dir, f"{model_prefix}_test_report.pkl")
)
print("[✓] Saved Train & Test Reports (.pkl)")


# ==========================================
# 4. SAVE FEATURE IMPORTANCE PLOT
# ==========================================
# Dynamic feature importance extraction based on architecture
if winning_type == "xgboost":
    importances = best_model.feature_importances_
    title_name = "XGBoost - Top 15 Feature Importances"
else:
    # LightGBM raw feature_importances_ defaults to split counts
    importances = best_model.feature_importances_
    title_name = "LightGBM - Top 15 Feature Importances"

features = X_train.columns
feat_imp_df = pd.DataFrame({"Feature": features, "Importance": importances})
feat_imp_df = feat_imp_df.sort_values(by="Importance", ascending=True).tail(15)

fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(
    feat_imp_df["Feature"], feat_imp_df["Importance"], color="#9467bd"
)  # Purple theme for Boosting
ax.set_title(title_name)
ax.set_xlabel("Relative Importance")
plt.tight_layout()

feat_imp_path = os.path.join(output_dir, f"{model_prefix}_feature_importance.png")
plt.savefig(feat_imp_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"[✓] Saved Feature Importance Plot: {feat_imp_path}")


# ==========================================
# 5. OPTIMIZED SAVE SHAP SUMMARY PLOT
# ==========================================
print("Extracting SHAP values (Optimized via Downsampling)...")

# Strategy: Randomly sample 100 rows from your data to keep calculations ultra fast
# Stratified sampling: 50 instances of Class 0 and 50 instances of Class 1


def get_stratified_sample(df, target_series, n_per_class=50):
    return df.groupby(target_series, group_keys=False).apply(
        lambda x: x.sample(min(len(x), n_per_class), random_state=42)
    )


# Assuming y_test contains your true labels (0s and 1s)
shap_sample = get_stratified_sample(X_test, y_test, n_per_class=100)


# Use TreeExplainer which natively optimizes for tree boosting methods
explainer = shap.TreeExplainer(best_model)
shap_values = explainer.shap_values(shap_sample, check_additivity=False)

# Formatting consistency across versions of LightGBM/XGBoost arrays
if isinstance(shap_values, list):
    # Handles cases where LightGBM/SHAP outputs lists for binary objectives
    shap_values_class1 = shap_values[1] if len(shap_values) > 1 else shap_values[0]
elif len(shap_values.shape) == 3:
    shap_values_class1 = shap_values[:, :, 1]
else:
    shap_values_class1 = shap_values

fig, ax = plt.subplots(figsize=(10, 6))
shap.summary_plot(shap_values_class1, shap_sample, show=False)
plt.title(f"{winning_type.upper()} - SHAP Summary Plot (Sampled)", fontsize=14, pad=20)
plt.tight_layout()

shap_path = os.path.join(output_dir, f"{model_prefix}_shap_summary.png")
plt.savefig(shap_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"[✓] Saved SHAP Summary Plot: {shap_path}")


# ==========================================
# 6. SAVE LIFT / GAIN CHART
# ==========================================
df_lift = pd.DataFrame({"y_true": y_test, "y_prob": y_test_probs})
df_lift = df_lift.sort_values(by="y_prob", ascending=False).reset_index(drop=True)

df_lift["percentage_data"] = (df_lift.index + 1) / len(df_lift) * 100
df_lift["cumulative_positives"] = df_lift["y_true"].cumsum()
total_positives = df_lift["y_true"].sum()
df_lift["cumulative_gain"] = (df_lift["cumulative_positives"] / total_positives) * 100

df_lift["baseline"] = df_lift["percentage_data"]
df_lift["lift"] = df_lift["cumulative_gain"] / df_lift["percentage_data"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Cumulative Gain Chart
ax1.plot(
    df_lift["percentage_data"],
    df_lift["cumulative_gain"],
    label=f"{winning_type.upper()}",
    color="#9467bd",
    lw=2,
)
ax1.plot(
    df_lift["percentage_data"],
    df_lift["baseline"],
    label="Random Guess",
    color="navy",
    linestyle="--",
)
ax1.set_xlabel("% of Sample Tested")
ax1.set_ylabel("% of Total Positive Targets Found")
ax1.set_title("Cumulative Gains Chart")
ax1.legend(loc="lower right")
ax1.grid(True, alpha=0.3)

# Lift Chart
ax2.plot(
    df_lift["percentage_data"],
    df_lift["lift"],
    label=f"{winning_type.upper()}",
    color="#9467bd",
    lw=2,
)
ax2.axhline(y=1, label="Random Guess", color="navy", linestyle="--")
ax2.set_xlabel("% of Sample Tested")
ax2.set_ylabel("Lift Multiplier")
ax2.set_title("Lift Chart")
ax2.legend(loc="upper right")
ax2.grid(True, alpha=0.3)

plt.tight_layout()
lift_gain_path = os.path.join(output_dir, f"{model_prefix}_lift_gain.png")
plt.savefig(lift_gain_path, dpi=150, bbox_inches="tight")
plt.close()

print(f"[✓] Saved Lift/Gain Chart: {lift_gain_path}")
print(f"\n[SUCCESS] All 6 Boosting model ({winning_type}) assets exported flawlessly!")


# cutoff threshold

# In[ ]:


# ==========================================
# 7. SAVE THRESHOLD CUTOFF ANALYSIS DATA
# ==========================================
# We save a clean copy without string formatting symbols (%) so Streamlit can chart it if needed
raw_business_rows = []

for t in thresholds:
    preds = (test_probs >= t).astype(int)
    tp = np.sum((preds == 1) & (y_test == 1))
    fp = np.sum((preds == 1) & (y_test == 0))
    fn = np.sum((preds == 0) & (y_test == 1))

    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds)

    raw_business_rows.append(
        {
            "Cutoff Threshold": t,
            "Recall (Buyers Caught)": float(recall),
            "Precision (Conversion Rate)": float(precision),
            "Accuracy": float(acc),
            "F1-Score": float(f1),
            "Total Coupons Sent": int(tp + fp),
            "Wasted Coupons": int(fp),
        }
    )

# Convert to DataFrame and export
df_cutoff_export = pd.DataFrame(raw_business_rows)
cutoff_path = os.path.join(output_dir, f"{model_prefix}_cutoff_analysis.csv")
df_cutoff_export.to_csv(cutoff_path, index=False)

print(f"[✓] Saved Threshold Cutoff Strategy Data: {cutoff_path}")

