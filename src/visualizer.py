"""
Visualization Module for Engine Diagnostics Dashboard.

This module provides all plotting functions used in the Streamlit
dashboard.  Every function returns a ``matplotlib.figure.Figure`` object
(never calls ``plt.show()``) so that Streamlit can render it with
``st.pyplot(fig)``.

Plotting standards:
    - Consistent color palette (seaborn "muted")
    - Titles, axis labels, and legends on every plot
    - ``fig.tight_layout()`` for clean spacing
    - Figures returned, not displayed inline

Functions:
    plot_sensor_trends: Sensor values over cycles for one engine.
    plot_degradation: RUL vs cycle for selected engines.
    plot_correlation_heatmap: Sensor-to-sensor correlation matrix.
    plot_sensor_distributions: Histogram/KDE for sensor columns.
    plot_anomalies: Sensor trend with anomaly points highlighted.
    plot_actual_vs_predicted: Scatter of true vs predicted RUL.
    plot_prediction_error_distribution: Residual histogram.
    plot_feature_importance: Horizontal bar chart of importances.
    plot_rul_distribution: Distribution of RUL values in dataset.
    plot_engine_lifecycle: Multi-sensor overlay for one engine.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ── Global Style ──────────────────────────────────────────────────────

sns.set_theme(style="whitegrid", palette="muted")

# Default figure size
_DEFAULT_FIGSIZE = (10, 5)
_WIDE_FIGSIZE = (12, 6)
_SQUARE_FIGSIZE = (8, 8)


# ── Sensor Trend Plots ───────────────────────────────────────────────


def plot_sensor_trends(
    df: pd.DataFrame,
    engine_id: int,
    sensors: list[str],
) -> plt.Figure:
    """Plot sensor values over cycles for a single engine.

    Args:
        df: DataFrame containing ``engine_id``, ``cycle``, and
            sensor columns.
        engine_id: The engine to plot.
        sensors: List of sensor column names to include.

    Returns:
        A matplotlib Figure.

    Example:
        >>> fig = plot_sensor_trends(df, engine_id=1, sensors=["sensor_2", "sensor_3"])
    """
    engine_data = df[df["engine_id"] == engine_id].sort_values("cycle")

    fig, axes = plt.subplots(
        len(sensors), 1,
        figsize=(_DEFAULT_FIGSIZE[0], 3 * len(sensors)),
        sharex=True,
    )
    if len(sensors) == 1:
        axes = [axes]

    for ax, sensor in zip(axes, sensors):
        ax.plot(engine_data["cycle"], engine_data[sensor], linewidth=1.2)
        ax.set_ylabel(sensor)
        ax.set_title(f"{sensor} — Engine {engine_id}")

    axes[-1].set_xlabel("Cycle")
    fig.tight_layout()
    return fig


# ── Degradation Plot ─────────────────────────────────────────────────


def plot_degradation(
    df: pd.DataFrame,
    engine_ids: list[int],
) -> plt.Figure:
    """Plot RUL vs cycle for selected engines.

    Args:
        df: DataFrame containing ``engine_id``, ``cycle``, and ``RUL``.
        engine_ids: List of engine IDs to overlay.

    Returns:
        A matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=_DEFAULT_FIGSIZE)

    for eid in engine_ids:
        engine_data = df[df["engine_id"] == eid].sort_values("cycle")
        ax.plot(engine_data["cycle"], engine_data["RUL"], label=f"Engine {eid}")

    ax.set_xlabel("Cycle")
    ax.set_ylabel("Remaining Useful Life (RUL)")
    ax.set_title("Engine Degradation — RUL Over Cycles")
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


# ── Correlation Heatmap ──────────────────────────────────────────────


def plot_correlation_heatmap(
    df: pd.DataFrame,
    columns: list[str],
) -> plt.Figure:
    """Plot a correlation matrix heatmap for selected columns.

    Args:
        df: DataFrame with numeric columns.
        columns: Columns to include in the correlation matrix.

    Returns:
        A matplotlib Figure.
    """
    corr = df[columns].corr()

    fig, ax = plt.subplots(figsize=_SQUARE_FIGSIZE)
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.5,
        ax=ax,
        cbar_kws={"shrink": 0.8},
        annot_kws={"size": 7},
    )
    ax.set_title("Sensor Correlation Matrix")
    fig.tight_layout()
    return fig


# ── Sensor Distribution Plots ────────────────────────────────────────


def plot_sensor_distributions(
    df: pd.DataFrame,
    columns: list[str],
    ncols: int = 3,
) -> plt.Figure:
    """Plot histograms with KDE curves for selected sensor columns.

    Args:
        df: DataFrame with sensor data.
        columns: Sensor columns to plot.
        ncols: Number of subplot columns per row.  Default 3.

    Returns:
        A matplotlib Figure.
    """
    nrows = (len(columns) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = np.array(axes).flatten()

    for i, col in enumerate(columns):
        sns.histplot(df[col], kde=True, ax=axes[i], bins=30)
        axes[i].set_title(col)
        axes[i].set_xlabel("")

    # Hide unused subplots
    for j in range(len(columns), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Sensor Value Distributions", y=1.02, fontsize=14)
    fig.tight_layout()
    return fig


# ── Anomaly Visualization ────────────────────────────────────────────


def plot_anomalies(
    df: pd.DataFrame,
    engine_id: int,
    sensor: str,
) -> plt.Figure:
    """Plot a sensor trend with anomaly points highlighted.

    Args:
        df: Anomaly-flagged DataFrame with ``is_anomaly`` column.
        engine_id: Engine to plot.
        sensor: Sensor column to display.

    Returns:
        A matplotlib Figure.
    """
    engine_data = df[df["engine_id"] == engine_id].sort_values("cycle")
    normal = engine_data[~engine_data["is_anomaly"]]
    anomalous = engine_data[engine_data["is_anomaly"]]

    fig, ax = plt.subplots(figsize=_DEFAULT_FIGSIZE)
    ax.plot(
        normal["cycle"], normal[sensor],
        color="steelblue", linewidth=1, label="Normal",
    )
    ax.scatter(
        anomalous["cycle"], anomalous[sensor],
        color="red", s=40, zorder=5, label="Anomaly", edgecolors="darkred",
    )
    ax.set_xlabel("Cycle")
    ax.set_ylabel(sensor)
    ax.set_title(f"Anomaly Detection — {sensor} — Engine {engine_id}")
    ax.legend()
    fig.tight_layout()
    return fig


# ── Actual vs Predicted ──────────────────────────────────────────────


def plot_actual_vs_predicted(
    y_actual: np.ndarray | pd.Series,
    y_predicted: np.ndarray | pd.Series,
) -> plt.Figure:
    """Scatter plot of true vs predicted RUL with a diagonal reference.

    Points close to the diagonal indicate accurate predictions.

    Args:
        y_actual: True RUL values.
        y_predicted: Predicted RUL values.

    Returns:
        A matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=(_DEFAULT_FIGSIZE[0], _DEFAULT_FIGSIZE[0]))

    ax.scatter(y_actual, y_predicted, alpha=0.6, edgecolors="k", linewidths=0.3, s=30)

    # Diagonal reference line
    lims = [
        min(min(y_actual), min(y_predicted)),
        max(max(y_actual), max(y_predicted)),
    ]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Perfect prediction")

    ax.set_xlabel("Actual RUL")
    ax.set_ylabel("Predicted RUL")
    ax.set_title("Actual vs Predicted RUL")
    ax.legend()
    fig.tight_layout()
    return fig


# ── Prediction Error Distribution ────────────────────────────────────


def plot_prediction_error_distribution(
    y_actual: np.ndarray | pd.Series,
    y_predicted: np.ndarray | pd.Series,
) -> plt.Figure:
    """Histogram of prediction residuals (actual - predicted).

    A distribution centred near zero indicates unbiased predictions.

    Args:
        y_actual: True RUL values.
        y_predicted: Predicted RUL values.

    Returns:
        A matplotlib Figure.
    """
    residuals = np.array(y_actual) - np.array(y_predicted)

    fig, ax = plt.subplots(figsize=_DEFAULT_FIGSIZE)
    sns.histplot(residuals, kde=True, bins=30, ax=ax)
    ax.axvline(0, color="red", linestyle="--", linewidth=1.2, label="Zero error")
    ax.set_xlabel("Prediction Error (Actual − Predicted)")
    ax.set_ylabel("Frequency")
    ax.set_title("RUL Prediction Error Distribution")
    ax.legend()
    fig.tight_layout()
    return fig


# ── Feature Importance ────────────────────────────────────────────────


def plot_feature_importance(
    importance_df: pd.DataFrame,
    top_n: int = 10,
) -> plt.Figure:
    """Horizontal bar chart of top-N feature importances.

    Args:
        importance_df: DataFrame with ``feature`` and ``importance``
                       columns (output of
                       :func:`model_trainer.get_feature_importance`).
        top_n: Number of features to display.  Default 10.

    Returns:
        A matplotlib Figure.
    """
    plot_data = importance_df.head(top_n).sort_values("importance")

    fig, ax = plt.subplots(figsize=(_DEFAULT_FIGSIZE[0], max(4, top_n * 0.5)))
    ax.barh(plot_data["feature"], plot_data["importance"], color="steelblue")
    ax.set_xlabel("Importance (Mean Decrease in Impurity)")
    ax.set_title(f"Top {top_n} Feature Importances")
    fig.tight_layout()
    return fig


# ── RUL Distribution ─────────────────────────────────────────────────


def plot_rul_distribution(df: pd.DataFrame) -> plt.Figure:
    """Plot the distribution of RUL values in the dataset.

    Args:
        df: DataFrame with a ``RUL`` column.

    Returns:
        A matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=_DEFAULT_FIGSIZE)
    sns.histplot(df["RUL"], kde=True, bins=50, ax=ax)
    ax.set_xlabel("Remaining Useful Life (cycles)")
    ax.set_ylabel("Frequency")
    ax.set_title("RUL Value Distribution")
    fig.tight_layout()
    return fig


# ── Engine Lifecycle ──────────────────────────────────────────────────


def plot_engine_lifecycle(
    df: pd.DataFrame,
    engine_id: int,
    sensors: list[str] | None = None,
) -> plt.Figure:
    """Multi-sensor overlay plot for one engine's full lifecycle.

    Uses a secondary y-axis style: all sensors are min-max normalised
    for visual comparison on the same scale.

    Args:
        df: DataFrame with sensor and cycle data.
        engine_id: Engine to visualize.
        sensors: Sensor columns to include.  Defaults to the first 6
                 sensor columns present.

    Returns:
        A matplotlib Figure.
    """
    from src.data_loader import SENSOR_COLUMNS

    engine_data = df[df["engine_id"] == engine_id].sort_values("cycle")

    if sensors is None:
        available = [c for c in SENSOR_COLUMNS if c in df.columns]
        sensors = available[:6]

    fig, ax = plt.subplots(figsize=_WIDE_FIGSIZE)

    for sensor in sensors:
        values = engine_data[sensor]
        # Normalise to [0, 1] for comparison
        vmin, vmax = values.min(), values.max()
        if vmax - vmin > 0:
            normed = (values - vmin) / (vmax - vmin)
        else:
            normed = values * 0  # constant sensor
        ax.plot(engine_data["cycle"], normed, label=sensor, linewidth=1.2)

    ax.set_xlabel("Cycle")
    ax.set_ylabel("Normalised Sensor Value")
    ax.set_title(f"Engine {engine_id} — Lifecycle Sensor Overview")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig
