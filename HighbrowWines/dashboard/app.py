"""Model Evaluation and Business Interpretability Dashboard.

This Streamlit application provides an interactive interface for evaluating
machine learning models (Linear, Tree, and Boosting architectures). It displays
performance reports, feature importances, business lift/gain profiles,
SHAP explainability plots, and interactive threshold optimization simulations.
"""

import os
import joblib
import pandas as pd
import streamlit as st

# ==========================================
# 1. PAGE & DIRECTORY CONFIGURATION
# ==========================================
st.set_page_config(page_title="Model Evaluation Dashboard", layout="wide")
st.title("🎯 Multi-Model Performance & Interpretability Dashboard")

# Define target folder path for binary, CSV, and image assets
MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")


# ==========================================
# 2. CACHED HELPER FUNCTIONS FOR LOADING
# ==========================================
@st.cache_data(show_spinner=False)
def load_pkl_report(filename: str) -> dict | None:
    """Safely loads a serialized model report dictionary from a pickle file.

    Args:
        filename (str): Name of the target .pkl file.

    Returns:
        dict | None: Loaded dictionary report if file exists, else None.
    """
    path = os.path.join(MODELS_DIR, filename)
    if os.path.exists(path):
        return joblib.load(path)
    return None


@st.cache_data(show_spinner=False)
def load_csv_data(filename: str) -> pd.DataFrame | None:
    """Safely reads a tabular asset into a pandas DataFrame.

    Args:
        filename (str): Name of the target .csv file.

    Returns:
        pd.DataFrame | None: Parsed DataFrame object if file exists, else None.
    """
    path = os.path.join(MODELS_DIR, filename)
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


def display_saved_image(filename: str, caption: str) -> None:
    """Renders a model evaluation image plot or shows a standard UI warning if missing.

    Args:
        filename (str): Target image filename (e.g., 'linear_lift_gain.png').
        caption (str): Descriptive caption string to place below the image asset.
    """
    path = os.path.join(MODELS_DIR, filename)
    if os.path.exists(path):
        st.image(path, caption=caption, use_container_width=True)
    else:
        st.warning(
            f"⚠️ Dynamic asset missing: `{filename}` was not found for this model type."
        )


# ==========================================
# 3. TAB RENDERERS (MODULAR UI COMPONENTS)
# ==========================================
def render_tab_classification_reports(model_choice: str, model_prefix: str) -> None:
    """Renders classification reports comparing training and testing performance.

    Extracts global tracking summaries (Log Loss, PR-AUC, CV scores) if present
    and handles table sanitization for clear presentation.

    Args:
        model_choice (str): Pretty-printed model display name (e.g., 'Linear').
        model_prefix (str): File-friendly architecture lowercase handle (e.g., 'linear').
    """
    st.header(f"Performance Reports: {model_choice} Model")

    train_report = load_pkl_report(f"{model_prefix}_train_report.pkl")
    test_report = load_pkl_report(f"{model_prefix}_test_report.pkl")

    if not (train_report and test_report):
        st.error(
            f"Missing Reports: Classification reports for `{model_prefix}` were not found in `dashboard/models/`."
        )
        return

    # Extract global validation metrics block if injected during training
    if "global_tracking" in test_report:
        tracking = test_report["global_tracking"]
        st.subheader("Global Optimization Metrics (Test Set)")
        m1, m2, m3 = st.columns(3)
        m1.metric("Log Loss", f"{tracking.get('log_loss', 0):.4f}")
        m2.metric("PR-AUC (Test)", f"{tracking.get('pr_auc', 0):.4f}")

        # Map dynamic contextual labels depending on optimization engines
        cv_label = (
            "Mean CV F1-Score"
            if model_prefix == "tree"
            else "Mean CV Optimization Metric"
        )
        m3.metric(cv_label, f"{tracking.get('mean_cv_pr_auc', 0):.4f}")
        st.markdown("---")

        # Strip metadata out to avoid crashing standard dataframe generation mapping
        test_report_clean = {
            k: v for k, v in test_report.items() if k != "global_tracking"
        }
    else:
        test_report_clean = test_report

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Training Set Metrics")
        st.dataframe(
            pd.DataFrame(train_report).T.style.format(precision=4),
            use_container_width=True,
        )
    with col2:
        st.subheader("Testing Set Metrics")
        st.dataframe(
            pd.DataFrame(test_report_clean).T.style.format(precision=4),
            use_container_width=True,
        )


def render_tab_feature_importance(model_choice: str, model_prefix: str) -> None:
    """Displays feature importances or model coefficients via external image assets.

    Args:
        model_choice (str): Pretty-printed model display name.
        model_prefix (str): Architecture lowercase prefix file system handle.
    """
    st.header(f"Feature Importance / Coefficients: {model_choice}")
    display_saved_image(
        f"{model_prefix}_feature_importance.png",
        f"{model_choice} Model - Feature Weight Layout",
    )


def render_tab_lift_gain(model_choice: str, model_prefix: str) -> None:
    """Renders interactive tools for examining Lift charts and Decile data tables.

    Provides a clean UI toggle for stakeholders looking to validate customer target
    density metrics and predictive multiplier statistics.

    Args:
        model_choice (str): Pretty-printed model display name.
        model_prefix (str): Architecture lowercase prefix file system handle.
    """
    st.header("Business Value Evaluation: Lift & Cumulative Gain")

    decile_df = load_csv_data(f"{model_prefix}_decile_table.csv")

    view_mode = st.radio(
        "Select Performance View Mode",
        options=["📊 Visual Charts", "📋 Decile Analysis Table"],
        horizontal=True,
    )
    st.markdown("---")

    if view_mode == "📊 Visual Charts":
        display_saved_image(
            f"{model_prefix}_lift_gain.png",
            f"{model_choice} Model - Lift & Gain Distribution",
        )

    elif view_mode == "📋 Decile Analysis Table":
        if decile_df is not None:
            st.subheader("Decile Performance Summary Matrix")
            st.markdown(
                "This matrix distributes your 40,000 test instances into 10 equal segments (4,000 records each) "
                "ordered by the model's prediction confidence."
            )

            # Apply clean business formatting conventions to metrics
            formatted_decile_df = decile_df.style.format(
                {
                    "total_customers": "{:,.0f}",
                    "actual_positives": "{:,.0f}",
                    "response_rate": "{:.2f}%",
                    "cumulative_gain": "{:.2f}%",
                    "decile_lift": "{:.2f}x",
                    "cumulative_lift": "{:.2f}x",
                }
            )
            st.dataframe(formatted_decile_df, use_container_width=True)
        else:
            st.warning(
                f"⚠️ Dynamic asset missing: `{model_prefix}_decile_table.csv` was not found for this model architecture."
            )


def render_tab_shap(model_choice: str, model_prefix: str) -> None:
    """Displays global model-agnostic explainability summary plots (SHAP).

    Args:
        model_choice (str): Pretty-printed model display name.
        model_prefix (str): Architecture lowercase prefix file system handle.
    """
    st.header("Model Agnostic Global Interpretability (SHAP)")
    display_saved_image(
        f"{model_prefix}_shap_summary.png",
        f"{model_choice} Model - SHAP Value Breakdown",
    )


def render_tab_threshold_optimizer(model_choice: str, model_prefix: str) -> None:
    """Renders the Precision-Recall line charts and an interactive threshold simulator.

    Allows managers to tweak classification parameters directly to track cost impacts,
    coupon volume targets, and resource leakage strategies.

    Args:
        model_choice (str): Pretty-printed model display name.
        model_prefix (str): Architecture lowercase prefix file system handle.
    """
    st.header("🎛️ Business Threshold & Decision Cost Simulator")
    st.markdown(
        "Adjusting the cutoff threshold allows you to prioritize catching more buyers (Recall) "
        "versus reducing wasted marketing budgets on non-buyers (Precision)."
    )

    cutoff_df = load_csv_data(f"{model_prefix}_cutoff_analysis.csv")

    if cutoff_df is not None:
        # Precision-Recall Tradeoff Line Chart display
        st.subheader("Precision-Recall Tradeoff Curve by Cutoff")
        chart_data = cutoff_df.set_index("Cutoff Threshold")[
            ["Recall (Buyers Caught)", "Precision (Conversion Rate)", "F1-Score"]
        ]
        st.line_chart(chart_data)

        # Dynamic strategy scenario controller slider setup
        st.markdown("---")
        st.subheader("Simulate Operating Strategy Outcome")

        selected_threshold = st.select_slider(
            "Select Target Operating Threshold Cutoff",
            options=cutoff_df["Cutoff Threshold"].tolist(),
            value=0.5,
        )

        # Grab configuration parameters corresponding to selected slide step
        row = cutoff_df[cutoff_df["Cutoff Threshold"] == selected_threshold].iloc[0]

        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        kpi1.metric("Recall (Buyers Caught %)", f"{row['Recall (Buyers Caught)']:.1%}")
        kpi2.metric(
            "Precision (Conversion %)", f"{row['Precision (Conversion Rate)']:.1%}"
        )
        kpi3.metric("Total Coupons Sent", f"{int(row['Total Coupons Sent']):,}")
        kpi4.metric(
            "Wasted Coupons Budget",
            f"{int(row['Wasted Coupons']):,}",
            delta=f"-{int(row['Wasted Coupons']):,}",
            delta_color="inverse",
        )

        # Full matrix view table
        st.markdown("#### Full Strategy Matrix Lookup Table")
        formatted_df = cutoff_df.style.format(
            {
                "Recall (Buyers Caught)": "{:.1%}",
                "Precision (Conversion Rate)": "{:.1%}",
                "Accuracy": "{:.1%}",
                "F1-Score": "{:.3f}",
                "Total Coupons Sent": "{:,.0f}",
                "Wasted Coupons": "{:,.0f}",
            }
        )
        st.dataframe(formatted_df, use_container_width=True)
    else:
        st.info(
            f"ℹ️ Cutoff data for `{model_choice}` hasn't been added yet. This feature will unlock automatically once `{model_prefix}_cutoff_analysis.csv` is exported."
        )


# ==========================================
# 4. MAIN APP EXECUTION FLOW
# ==========================================
def main() -> None:
    """Main application execution pipeline.

    Handles global layout architecture orchestration, configures sidebar selections,
    creates core navigational tabs, and directs processing workflows.
    """
    # Setup global Sidebar Controller components
    st.sidebar.header("Dashboard Controls")
    model_choice = st.sidebar.selectbox(
        "Select Model Architecture", options=["Linear", "Tree", "Boosting"], index=0
    )
    model_prefix = model_choice.lower()
    st.sidebar.markdown(f"**Current Architecture:** `{model_choice}`")

    # Set up tab container structures
    tabs = st.tabs(
        [
            "📋 Classification Reports",
            "📊 Feature Importance",
            "📈 Lift & Gain Curves",
            "💡 SHAP Explanations",
            "🎛️ Business Threshold Optimizer",
        ]
    )

    # Route navigation requests directly to sub-render layouts
    with tabs[0]:
        render_tab_classification_reports(model_choice, model_prefix)
    with tabs[1]:
        render_tab_feature_importance(model_choice, model_prefix)
    with tabs[2]:
        render_tab_lift_gain(model_choice, model_prefix)
    with tabs[3]:
        render_tab_shap(model_choice, model_prefix)
    with tabs[4]:
        render_tab_threshold_optimizer(model_choice, model_prefix)


if __name__ == "__main__":
    main()
