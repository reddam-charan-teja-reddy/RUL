"""
Anomaly Detection Module for Engine Sensor Data.

This module provides Z-score based anomaly detection to flag abnormal
engine behavior in CMAPSS sensor data.  Anomalies may indicate
accelerated degradation, sensor faults, or unusual operating conditions.

In a predictive maintenance context, detected anomalies can trigger
inspection workflows and are one signal among many (alongside RUL
predictions) for maintenance scheduling decisions.

Functions:
    detect_anomalies_zscore: Flag rows where sensor readings deviate
                              beyond a Z-score threshold.
    get_anomaly_summary: Aggregate anomaly statistics across engines.
    get_anomalous_engines: List engines exceeding an anomaly count.
    get_anomaly_details: Return anomaly rows for a specific engine.
"""

from typing import Any

import numpy as np
import pandas as pd

from src.data_loader import SENSOR_COLUMNS


# ── Z-Score Anomaly Detection ─────────────────────────────────────────


def detect_anomalies_zscore(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    threshold: float = 3.0,
) -> pd.DataFrame:
    """Flag rows where any sensor Z-score exceeds the threshold.

    For each selected column, the Z-score is computed as
    ``(x - mean) / std``.  A row is flagged as anomalous if **any** of
    its sensor Z-scores exceed *threshold* in absolute value.

    Args:
        df: DataFrame with sensor columns (raw or processed).
        columns: Sensor columns to evaluate.  Defaults to all sensor
                 columns present in *df*.
        threshold: Absolute Z-score cutoff.  Default is 3.0
                   (≈ 0.27 % of normally-distributed data).

    Returns:
        A copy of *df* with two additional columns:
            - ``is_anomaly`` (bool): ``True`` for anomalous rows.
            - ``max_zscore`` (float): The maximum absolute Z-score
              across evaluated sensors for that row.

    Raises:
        ValueError: If no valid sensor columns are found.

    Example:
        >>> flagged = detect_anomalies_zscore(df, threshold=3.0)
        >>> flagged["is_anomaly"].sum()
        42
    """
    if columns is None:
        columns = [c for c in SENSOR_COLUMNS if c in df.columns]

    if not columns:
        raise ValueError("No valid sensor columns found for anomaly detection.")

    result = df.copy()

    # Compute Z-scores for selected columns
    sensor_data = result[columns]
    means = sensor_data.mean()
    stds = sensor_data.std()

    # Avoid division by zero for constant columns
    stds = stds.replace(0, np.nan)

    z_scores = ((sensor_data - means) / stds).abs()

    # A row is anomalous if any sensor exceeds the threshold
    result["max_zscore"] = z_scores.max(axis=1)
    result["is_anomaly"] = result["max_zscore"] > threshold

    return result


# ── Anomaly Summary ───────────────────────────────────────────────────


def get_anomaly_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Aggregate anomaly statistics from a flagged DataFrame.

    Args:
        df: DataFrame containing ``is_anomaly`` and ``engine_id`` columns
            (output of :func:`detect_anomalies_zscore`).

    Returns:
        Dictionary with:
            - ``total_rows``: Total number of data rows.
            - ``total_anomalies``: Count of anomalous rows.
            - ``anomaly_percentage``: Percentage of rows flagged.
            - ``engines_with_anomalies``: Number of engines that have
              at least one anomaly.
            - ``anomalies_per_engine``: Dictionary mapping engine_id to
              its anomaly count (only engines with anomalies > 0).

    Raises:
        ValueError: If ``is_anomaly`` column is missing.

    Example:
        >>> summary = get_anomaly_summary(flagged_df)
        >>> summary["anomaly_percentage"]
        0.42
    """
    if "is_anomaly" not in df.columns:
        raise ValueError(
            "DataFrame must contain 'is_anomaly' column. "
            "Run detect_anomalies_zscore() first."
        )

    total = len(df)
    anomalies = int(df["is_anomaly"].sum())
    pct = round(anomalies / total * 100, 2) if total > 0 else 0.0

    per_engine = (
        df[df["is_anomaly"]]
        .groupby("engine_id")
        .size()
        .sort_values(ascending=False)
        .to_dict()
    )

    return {
        "total_rows": total,
        "total_anomalies": anomalies,
        "anomaly_percentage": pct,
        "engines_with_anomalies": len(per_engine),
        "anomalies_per_engine": per_engine,
    }


# ── Engine-Level Queries ──────────────────────────────────────────────


def get_anomalous_engines(
    df: pd.DataFrame, min_anomalies: int = 1
) -> list[int]:
    """Return engine IDs whose anomaly count meets or exceeds a threshold.

    Args:
        df: Anomaly-flagged DataFrame.
        min_anomalies: Minimum number of anomalies for an engine to be
                       included.  Default is 1.

    Returns:
        Sorted list of engine IDs.

    Example:
        >>> engines = get_anomalous_engines(flagged_df, min_anomalies=5)
        >>> len(engines)
        12
    """
    if "is_anomaly" not in df.columns:
        raise ValueError("DataFrame must contain 'is_anomaly' column.")

    counts = df[df["is_anomaly"]].groupby("engine_id").size()
    return sorted(counts[counts >= min_anomalies].index.tolist())


def get_anomaly_details(
    df: pd.DataFrame, engine_id: int
) -> pd.DataFrame:
    """Return all anomalous rows for a specific engine.

    Args:
        df: Anomaly-flagged DataFrame.
        engine_id: The engine to inspect.

    Returns:
        DataFrame containing only the anomalous rows for *engine_id*.
        Returns an empty DataFrame if no anomalies exist for that engine.

    Example:
        >>> details = get_anomaly_details(flagged_df, engine_id=42)
        >>> details.shape[0]
        3
    """
    if "is_anomaly" not in df.columns:
        raise ValueError("DataFrame must contain 'is_anomaly' column.")

    mask = (df["engine_id"] == engine_id) & df["is_anomaly"]
    return df[mask].copy()
