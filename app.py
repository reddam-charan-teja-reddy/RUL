"""
Engine RUL Prediction & Diagnostics Dashboard.

Streamlit application that orchestrates all analysis modules to present
an interactive engine diagnostics and predictive maintenance dashboard.

Run with:
    streamlit run app.py

Sections:
    1. Dataset Overview
    2. Data Quality
    3. Degradation Analysis
    4. Anomaly Detection
    5. RUL Prediction
    6. Engineering Insights
"""

import os

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st

# Use non-interactive backend for Streamlit (avoid Tkinter issues)
matplotlib.use("Agg")

from src.data_loader import (
    COLUMN_NAMES,
    SENSOR_COLUMNS,
    SENSOR_DESCRIPTIONS,
    get_dataset_summary,
    load_dataset,
    load_rul,
    validate_columns,
    validate_data_integrity,
)
from src.preprocessor import (
    compute_rul,
    drop_low_variance,
    get_processing_summary,
    identify_low_variance_sensors,
    normalize_features,
    prepare_features_and_target,
)
from src.anomaly_detector import (
    detect_anomalies_zscore,
    get_anomalous_engines,
    get_anomaly_details,
    get_anomaly_summary,
)
from src.model_trainer import (
    evaluate_model,
    get_feature_importance,
    get_predictions,
    save_model,
    train_model,
)
from src.visualizer import (
    plot_actual_vs_predicted,
    plot_anomalies,
    plot_correlation_heatmap,
    plot_degradation,
    plot_engine_lifecycle,
    plot_feature_importance,
    plot_prediction_error_distribution,
    plot_rul_distribution,
    plot_sensor_distributions,
    plot_sensor_trends,
)

# ── Page Configuration ────────────────────────────────────────────────

st.set_page_config(
    page_title="Engine RUL Diagnostics",
    page_icon="⚙️",
    layout="wide",
)

# ── Data Paths ────────────────────────────────────────────────────────

DATA_DIR = os.path.join("data", "raw")
TRAIN_PATH = os.path.join(DATA_DIR, "train_FD001.txt")
TEST_PATH = os.path.join(DATA_DIR, "test_FD001.txt")
RUL_PATH = os.path.join(DATA_DIR, "RUL_FD001.txt")
MODEL_PATH = os.path.join("models", "rf_rul_model.joblib")


# ── Cached Data Loading ──────────────────────────────────────────────


@st.cache_data
def load_all_data():
    """Load and preprocess all datasets. Cached to avoid reloading."""
    train_df = load_dataset(TRAIN_PATH)
    test_df = load_dataset(TEST_PATH)
    rul_series = load_rul(RUL_PATH)
    return train_df, test_df, rul_series


@st.cache_data
def preprocess_data(train_df, test_df, rul_series):
    """Run full preprocessing pipeline. Cached."""
    # Compute RUL for training data
    train_rul = compute_rul(train_df, clip_limit=125)

    # Identify low-variance columns
    low_var_cols = identify_low_variance_sensors(train_rul, threshold=0.01)

    # Drop low-variance
    train_clean = drop_low_variance(train_rul, low_var_cols)

    # Normalise features
    feature_cols = [
        c for c in train_clean.columns
        if c not in {"engine_id", "cycle", "RUL"}
    ]
    train_norm, scaler = normalize_features(train_clean, columns=feature_cols)

    # Prepare test data with same pipeline
    # For test data, compute RUL using the provided true RUL values
    test_rul = _compute_test_rul(test_df, rul_series)
    test_clean = drop_low_variance(test_rul, low_var_cols)
    test_feature_cols = [
        c for c in test_clean.columns
        if c not in {"engine_id", "cycle", "RUL"}
    ]
    test_norm, _ = normalize_features(test_clean, columns=test_feature_cols, scaler=scaler)

    return train_norm, test_norm, low_var_cols, scaler


def _compute_test_rul(test_df, rul_series):
    """Compute RUL for each row in the test dataset.

    For test data the true RUL is given for the *last* cycle only.
    We derive per-row RUL as:
        last_cycle_rul + (max_cycle_in_test - current_cycle)
    """
    result = test_df.copy()
    rul_values = []
    for eid, grp in result.groupby("engine_id"):
        max_cycle = grp["cycle"].max()
        true_rul_at_end = int(rul_series.loc[eid])
        grp_rul = true_rul_at_end + (max_cycle - grp["cycle"])
        rul_values.append(grp_rul)
    result["RUL"] = pd.concat(rul_values)
    result["RUL"] = result["RUL"].clip(upper=125)
    return result


@st.cache_resource
def train_cached_model(X_train, y_train):
    """Train model once and cache. Uses cache_resource for model object."""
    return train_model(X_train, y_train, n_estimators=100, random_state=42)


# ── Main Application ──────────────────────────────────────────────────


def main():
    """Main dashboard entry point."""
    st.title("⚙️ Engine RUL Prediction & Diagnostics System")
    st.markdown(
        "Interactive dashboard for NASA CMAPSS FD001 turbofan engine "
        "degradation analysis and Remaining Useful Life prediction."
    )

    # ── Check if data exists ──────────────────────────────────────
    if not all(os.path.isfile(p) for p in [TRAIN_PATH, TEST_PATH, RUL_PATH]):
        st.error(
            "**Dataset files not found.** Please place the CMAPSS FD001 "
            "files in `data/raw/`:\n"
            "- `train_FD001.txt`\n"
            "- `test_FD001.txt`\n"
            "- `RUL_FD001.txt`\n\n"
            "Download from: "
            "[NASA Prognostics Data Repository]"
            "(https://data.nasa.gov/Aerospace/CMAPSS-Jet-Engine-Simulated-Data/ff5v-kuh6)"
        )
        st.stop()

    # ── Load data ─────────────────────────────────────────────────
    train_df, test_df, rul_series = load_all_data()
    train_norm, test_norm, low_var_cols, scaler = preprocess_data(
        train_df, test_df, rul_series
    )

    # Prepare features and target
    X_train, y_train = prepare_features_and_target(train_norm)
    X_test, y_test = prepare_features_and_target(test_norm)

    # Train model
    model = train_cached_model(X_train, y_train)
    y_pred = get_predictions(model, X_test)
    metrics = evaluate_model(model, X_test, y_test)
    importance_df = get_feature_importance(model, X_train.columns.tolist())

    # ── Sidebar Navigation ────────────────────────────────────────
    st.sidebar.header("Navigation")
    section = st.sidebar.radio(
        "Go to section:",
        [
            "📊 Dataset Overview",
            "🔍 Data Quality",
            "📉 Degradation Analysis",
            "⚠️ Anomaly Detection",
            "🤖 RUL Prediction",
            "💡 Engineering Insights",
        ],
    )

    # ── Sidebar Filters ───────────────────────────────────────────
    st.sidebar.header("Filters")
    all_engine_ids = sorted(train_df["engine_id"].unique())
    selected_engine = st.sidebar.selectbox(
        "Select Engine ID", all_engine_ids, index=0
    )

    available_sensors = [c for c in SENSOR_COLUMNS if c in train_norm.columns]
    selected_sensors = st.sidebar.multiselect(
        "Select Sensors",
        available_sensors,
        default=available_sensors[:3] if available_sensors else [],
    )

    # ── Section Routing ───────────────────────────────────────────
    if section == "📊 Dataset Overview":
        render_dataset_overview(train_df, test_df, rul_series)
    elif section == "🔍 Data Quality":
        render_data_quality(train_df, train_norm, low_var_cols, available_sensors)
    elif section == "📉 Degradation Analysis":
        train_with_rul = compute_rul(train_df, clip_limit=125)
        render_degradation_analysis(
            train_with_rul, selected_engine, selected_sensors, all_engine_ids
        )
    elif section == "⚠️ Anomaly Detection":
        render_anomaly_detection(train_norm, selected_engine, available_sensors)
    elif section == "🤖 RUL Prediction":
        render_rul_prediction(metrics, y_test, y_pred, importance_df)
    elif section == "💡 Engineering Insights":
        render_engineering_insights(importance_df, metrics)


# ── Section Renderers ─────────────────────────────────────────────────


def render_dataset_overview(train_df, test_df, rul_series):
    """Render the Dataset Overview section."""
    st.header("📊 Dataset Overview")
    st.markdown(
        "Summary of the NASA CMAPSS FD001 Turbofan Engine Degradation "
        "dataset used in this analysis."
    )

    summary = get_dataset_summary(train_df)

    # Metric cards
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Engines", summary["num_engines"])
    col2.metric("Total Rows", f"{summary['num_rows']:,}")
    col3.metric("Sensors", summary["num_sensors"])
    col4.metric("Avg Cycles/Engine", summary["avg_cycles_per_engine"])

    col5, col6, col7, col8 = st.columns(4)
    col5.metric("Min Lifecycle", f"{summary['min_cycles']} cycles")
    col6.metric("Max Lifecycle", f"{summary['max_cycles']} cycles")
    col7.metric("Test Engines", test_df["engine_id"].nunique())
    col8.metric("Columns", summary["num_columns"])

    # Sample data
    st.subheader("Sample Data (First 10 Rows)")
    st.dataframe(train_df.head(10), use_container_width=True)

    # Column information
    st.subheader("Column Schema")
    schema_data = []
    for col in COLUMN_NAMES:
        dtype = str(train_df[col].dtype)
        non_null = int(train_df[col].notna().sum())
        desc = ""
        if col in SENSOR_DESCRIPTIONS:
            info = SENSOR_DESCRIPTIONS[col]
            desc = f"{info['symbol']} — {info['desc']}"
        elif col == "engine_id":
            desc = "Engine unit identifier"
        elif col == "cycle":
            desc = "Time cycle index"
        elif col.startswith("op_setting"):
            desc = f"Operational setting {col[-1]}"
        schema_data.append({
            "Column": col,
            "Type": dtype,
            "Non-Null": non_null,
            "Description": desc,
        })
    st.dataframe(pd.DataFrame(schema_data), use_container_width=True)


def render_data_quality(train_df, train_norm, low_var_cols, available_sensors):
    """Render the Data Quality section."""
    st.header("🔍 Data Quality Analysis")

    # Validation report
    st.subheader("Column Validation")
    col_report = validate_columns(train_df)
    if col_report["valid"]:
        st.success("✅ Column schema is valid — all 26 expected columns present.")
    else:
        st.error(f"❌ Column mismatch. Missing: {col_report['missing']}")

    st.subheader("Data Integrity Checks")
    integrity = validate_data_integrity(train_df)
    for check_name, check_result in integrity["checks"].items():
        label = check_name.replace("_", " ").title()
        if check_result["passed"]:
            st.success(f"✅ {label}")
        else:
            st.warning(f"⚠️ {label} — see details")
            st.json(check_result)

    # Missing values
    st.subheader("Missing Values")
    null_counts = train_df.isnull().sum()
    if null_counts.sum() == 0:
        st.info("No missing values detected in the training dataset.")
    else:
        st.dataframe(null_counts[null_counts > 0].to_frame("Null Count"))

    # Low-variance columns removed
    st.subheader("Low-Variance Columns Removed")
    if low_var_cols:
        st.info(
            f"**{len(low_var_cols)}** columns removed due to near-zero "
            f"variance: `{'`, `'.join(low_var_cols)}`"
        )
    else:
        st.info("No columns removed for low variance.")

    # Statistical summary
    st.subheader("Statistical Summary")
    st.dataframe(train_df.describe().T, use_container_width=True)

    # Distributions
    if available_sensors:
        st.subheader("Sensor Distributions")
        plot_sensors = available_sensors[:9]  # Limit for performance
        fig = plot_sensor_distributions(train_df, plot_sensors)
        st.pyplot(fig)

    # Correlation heatmap
    if len(available_sensors) >= 2:
        st.subheader("Sensor Correlation Matrix")
        fig = plot_correlation_heatmap(train_norm, available_sensors)
        st.pyplot(fig)


def render_degradation_analysis(train_rul_df, selected_engine, selected_sensors, all_engine_ids):
    """Render the Degradation Analysis section."""
    st.header("📉 Degradation & Pattern Analysis")

    # RUL curve for selected engine
    st.subheader(f"RUL Degradation — Engine {selected_engine}")
    fig = plot_degradation(train_rul_df, [selected_engine])
    st.pyplot(fig)

    # Sensor trends for selected engine
    if selected_sensors:
        st.subheader(f"Sensor Trends — Engine {selected_engine}")
        fig = plot_sensor_trends(train_rul_df, selected_engine, selected_sensors)
        st.pyplot(fig)

    # Engine lifecycle overview
    st.subheader(f"Lifecycle Overview — Engine {selected_engine}")
    fig = plot_engine_lifecycle(train_rul_df, selected_engine)
    st.pyplot(fig)

    # Multi-engine comparison
    st.subheader("Multi-Engine Comparison")
    compare_engines = st.multiselect(
        "Select engines to compare",
        all_engine_ids,
        default=all_engine_ids[:3],
        key="compare_engines",
    )
    if compare_engines:
        fig = plot_degradation(train_rul_df, compare_engines)
        st.pyplot(fig)

    # RUL distribution
    st.subheader("RUL Value Distribution")
    fig = plot_rul_distribution(train_rul_df)
    st.pyplot(fig)


def render_anomaly_detection(train_norm, selected_engine, available_sensors):
    """Render the Anomaly Detection section."""
    st.header("⚠️ Anomaly Detection")

    st.markdown(
        "Anomaly detection uses **Z-score analysis** to flag data points "
        "where sensor readings deviate significantly from normal operating "
        "ranges. This helps identify engines that may be experiencing "
        "accelerated degradation or sensor faults."
    )

    # Threshold slider
    threshold = st.slider(
        "Z-Score Threshold",
        min_value=1.0,
        max_value=5.0,
        value=3.0,
        step=0.1,
        help="Lower thresholds flag more anomalies (higher sensitivity).",
    )

    # Run anomaly detection
    flagged_df = detect_anomalies_zscore(
        train_norm, columns=available_sensors, threshold=threshold
    )
    summary = get_anomaly_summary(flagged_df)

    # Metrics
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Anomalies", f"{summary['total_anomalies']:,}")
    col2.metric("Anomaly Rate", f"{summary['anomaly_percentage']}%")
    col3.metric("Engines Affected", summary["engines_with_anomalies"])

    # Most anomalous engines
    if summary["anomalies_per_engine"]:
        st.subheader("Anomaly Counts by Engine")
        anomaly_counts = pd.DataFrame(
            list(summary["anomalies_per_engine"].items()),
            columns=["Engine ID", "Anomaly Count"],
        ).head(15)
        st.bar_chart(
            anomaly_counts.set_index("Engine ID"),
        )

    # Anomaly visualization for selected engine
    if available_sensors:
        st.subheader(f"Anomaly Visualization — Engine {selected_engine}")
        sensor_for_plot = st.selectbox(
            "Sensor to visualize",
            available_sensors,
            index=0,
            key="anomaly_sensor",
        )
        fig = plot_anomalies(flagged_df, selected_engine, sensor_for_plot)
        st.pyplot(fig)

    # Anomaly details table
    details = get_anomaly_details(flagged_df, selected_engine)
    if not details.empty:
        st.subheader(f"Anomaly Details — Engine {selected_engine}")
        st.dataframe(
            details[["cycle", "max_zscore"] + available_sensors[:5]],
            use_container_width=True,
        )
    else:
        st.info(f"No anomalies detected for Engine {selected_engine} at this threshold.")


def render_rul_prediction(metrics, y_test, y_pred, importance_df):
    """Render the RUL Prediction section."""
    st.header("🤖 RUL Prediction Performance")

    st.markdown(
        "A **Random Forest Regressor** is trained on processed sensor data "
        "to predict the Remaining Useful Life of each engine. Below are "
        "the model's performance metrics on the held-out test set."
    )

    # Metrics cards
    col1, col2, col3 = st.columns(3)
    col1.metric("RMSE", f"{metrics['rmse']:.2f} cycles")
    col2.metric("MAE", f"{metrics['mae']:.2f} cycles")
    col3.metric("R² Score", f"{metrics['r2']:.4f}")

    # Actual vs Predicted
    st.subheader("Actual vs Predicted RUL")
    fig = plot_actual_vs_predicted(y_test, y_pred)
    st.pyplot(fig)

    # Prediction error distribution
    st.subheader("Prediction Error Distribution")
    fig = plot_prediction_error_distribution(y_test, y_pred)
    st.pyplot(fig)

    # Feature importance
    st.subheader("Top 10 Feature Importances")
    fig = plot_feature_importance(importance_df, top_n=10)
    st.pyplot(fig)

    st.subheader("Feature Importance Table")
    st.dataframe(importance_df, use_container_width=True)


def render_engineering_insights(importance_df, metrics):
    """Render the Engineering Insights section."""
    st.header("💡 Engineering Insights")

    # Top sensors
    top_features = importance_df.head(5)
    top_sensor_names = top_features["feature"].tolist()

    st.subheader("Key Sensor Influence on Engine Health")
    st.markdown(
        "The following sensors have the **greatest influence** on "
        "predicting Remaining Useful Life, based on feature importance "
        "from the trained Random Forest model:"
    )
    for _, row in top_features.iterrows():
        feat = row["feature"]
        imp = row["importance"]
        if feat in SENSOR_DESCRIPTIONS:
            info = SENSOR_DESCRIPTIONS[feat]
            st.markdown(
                f"- **{feat}** ({info['symbol']}) — {info['desc']} — "
                f"Importance: {imp:.4f}"
            )
        else:
            st.markdown(f"- **{feat}** — Importance: {imp:.4f}")

    st.subheader("Degradation Patterns")
    st.markdown(
        """
        Turbofan engines exhibit characteristic degradation patterns visible
        in sensor readings:

        - **Temperature sensors** (T24, T30, T50) tend to **increase** over
          the engine lifecycle as thermal efficiency degrades.
        - **Pressure sensors** (P30, Ps30) show gradual decline reflecting
          compressor wear.
        - **Speed-related sensors** (NRf, NRc) deviate from baseline as
          the control system compensates for degradation.
        - The degradation is **gradual and monotonic** in FD001 (single fault
          mode — HPC degradation), making it amenable to trend-based prediction.
        """
    )

    st.subheader("Predictive Maintenance Value")
    st.markdown(
        f"""
        **Model Performance Context:**
        - RMSE of **{metrics['rmse']:.2f}** cycles means predictions are,
          on average, within ~{metrics['rmse']:.0f} cycles of the true RUL.
        - R² of **{metrics['r2']:.4f}** indicates the model explains
          {metrics['r2'] * 100:.1f}% of the variance in engine remaining life.

        **Maintenance Implications:**
        1. **Proactive Scheduling:** Engines with predicted RUL below a
           safety threshold (e.g., 30 cycles) can be scheduled for
           maintenance _before_ failure occurs.
        2. **Cost Reduction:** Avoids both premature maintenance (wasting
           remaining useful life) and late maintenance (risking failure).
        3. **Fleet Optimisation:** Rank engines by predicted RUL to
           prioritise inspection and maintenance resources.
        """
    )

    st.subheader("Anomaly Detection in Predictive Maintenance")
    st.markdown(
        """
        Anomaly detection complements RUL prediction by providing
        **early warning signals** of unusual engine behaviour:

        - **Sudden sensor spikes** may indicate incipient component failure
          not yet reflected in the degradation trend.
        - **False positives** are acceptable at moderate rates — they trigger
          inspections, not automatic shutdowns.
        - Engines with **high anomaly counts** approaching end-of-life are
          higher-priority candidates for maintenance.
        - Combining anomaly flags with RUL predictions creates a
          **two-signal decision framework**: trend-based + event-based.

        In production systems, these alerts would feed into a
        Computerised Maintenance Management System (CMMS) for
        work-order generation and scheduling.
        """
    )

    st.subheader("Limitations & Future Work")
    st.markdown(
        """
        - **FD001 is a single-condition, single-fault dataset.** Real
          engines operate across multiple conditions and fault modes
          (FD002–FD004 address this).
        - **Z-score anomaly detection** assumes roughly normal sensor
          distributions. More advanced methods (Isolation Forest, DBSCAN)
          may capture complex patterns.
        - **Random Forest** provides a strong baseline but deep learning
          approaches (LSTM, Transformer) can capture temporal dependencies
          in the sequential sensor data.
        - **RUL clipping at 125** assumes a piecewise-linear degradation
          model. The optimal clip value could be tuned.
        """
    )


# ── Entry Point ───────────────────────────────────────────────────────

if __name__ == "__main__":
    main()
