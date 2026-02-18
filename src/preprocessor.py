"""
Data Preprocessing Module for CMAPSS FD001 Dataset.

This module transforms raw loaded data into model-ready features.
Key operations include computing Remaining Useful Life (RUL),
identifying and removing low-variance sensors, normalizing features,
and splitting data into feature matrices and targets.

Functions:
    compute_rul: Calculate RUL for each engine cycle.
    identify_low_variance_sensors: Find near-constant sensor columns.
    drop_low_variance: Remove specified columns from a DataFrame.
    normalize_features: Apply MinMaxScaler to selected columns.
    prepare_features_and_target: Split processed data into X and y.
    get_processing_summary: Compare before/after processing states.
"""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src.data_loader import SENSOR_COLUMNS, OP_SETTING_COLUMNS


# ── RUL Computation ───────────────────────────────────────────────────


def compute_rul(df: pd.DataFrame, clip_limit: int | None = 125) -> pd.DataFrame:
    """Compute Remaining Useful Life for each engine cycle.

    RUL is defined as ``max_cycle_for_engine - current_cycle``. The last
    cycle of each engine has RUL = 0 (point of failure).

    Optionally clips RUL at *clip_limit* (piecewise-linear degradation
    model).  When an engine has many cycles remaining, the exact number
    is less meaningful — clipping at 125 is standard practice for FD001.

    Args:
        df: DataFrame containing ``engine_id`` and ``cycle`` columns.
        clip_limit: Maximum RUL value.  Set to ``None`` to disable
                    clipping.  Default is 125 (standard for FD001).

    Returns:
        A copy of *df* with an additional ``RUL`` column.

    Raises:
        ValueError: If ``engine_id`` or ``cycle`` columns are missing.

    Example:
        >>> processed = compute_rul(raw_df, clip_limit=125)
        >>> processed.loc[processed.groupby("engine_id")["cycle"].idxmax(), "RUL"].unique()
        array([0])
    """
    for col in ("engine_id", "cycle"):
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' is missing from DataFrame.")

    result = df.copy()

    # Max cycle per engine = failure point
    max_cycles = result.groupby("engine_id")["cycle"].transform("max")
    result["RUL"] = max_cycles - result["cycle"]

    if clip_limit is not None:
        result["RUL"] = result["RUL"].clip(upper=clip_limit)

    return result


# ── Low-Variance Detection ────────────────────────────────────────────


def identify_low_variance_sensors(
    df: pd.DataFrame,
    threshold: float = 0.01,
    columns: list[str] | None = None,
) -> list[str]:
    """Identify sensor columns with variance below a threshold.

    Low-variance sensors carry little information and may add noise to
    models.  In CMAPSS FD001, sensors 1, 5, 6, 10, 16, 18, 19 and
    ``op_setting_3`` are typically near-constant.

    Args:
        df: DataFrame with sensor columns.
        threshold: Variance cutoff — columns with variance strictly
                   below this value are flagged.  Default is 0.01.
        columns: Columns to evaluate.  Defaults to all sensor columns
                 plus operational settings.

    Returns:
        List of column names whose variance is below *threshold*.

    Example:
        >>> low_var = identify_low_variance_sensors(processed_df, threshold=0.01)
        >>> "sensor_1" in low_var
        True
    """
    if columns is None:
        columns = [c for c in SENSOR_COLUMNS + OP_SETTING_COLUMNS if c in df.columns]

    variances = df[columns].var()
    return variances[variances < threshold].index.tolist()


def drop_low_variance(
    df: pd.DataFrame, columns: list[str]
) -> pd.DataFrame:
    """Remove specified columns from a DataFrame.

    Args:
        df: Input DataFrame.
        columns: Column names to drop.

    Returns:
        DataFrame without the dropped columns.

    Example:
        >>> cleaned = drop_low_variance(df, ["sensor_1", "sensor_5"])
        >>> "sensor_1" in cleaned.columns
        False
    """
    existing = [c for c in columns if c in df.columns]
    return df.drop(columns=existing)


# ── Normalization ─────────────────────────────────────────────────────


def normalize_features(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    scaler: MinMaxScaler | None = None,
) -> tuple[pd.DataFrame, MinMaxScaler]:
    """Apply MinMax normalization to selected feature columns.

    If no *scaler* is provided, a new one is fitted on *df*.  Passing a
    pre-fitted scaler (e.g., from the training set) allows consistent
    transformation of test data.

    Args:
        df: DataFrame to normalize.
        columns: Columns to scale.  Defaults to all sensor columns
                 present in *df*.
        scaler: A pre-fitted ``MinMaxScaler``.  If ``None``, a new
                scaler is fitted on *df[columns]*.

    Returns:
        A tuple of ``(normalized_df, fitted_scaler)``.

    Example:
        >>> norm_df, scaler = normalize_features(train_df)
        >>> norm_test_df, _ = normalize_features(test_df, scaler=scaler)
    """
    result = df.copy()

    if columns is None:
        columns = [c for c in SENSOR_COLUMNS + OP_SETTING_COLUMNS if c in result.columns]

    if scaler is None:
        scaler = MinMaxScaler()
        result[columns] = scaler.fit_transform(result[columns])
    else:
        result[columns] = scaler.transform(result[columns])

    return result, scaler


# ── Feature / Target Split ────────────────────────────────────────────


# Columns that are identifiers, not features
_IDENTIFIER_COLUMNS = {"engine_id", "cycle", "RUL"}


def prepare_features_and_target(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Split a processed DataFrame into feature matrix X and target y.

    ``engine_id``, ``cycle``, and ``RUL`` are excluded from features.

    Args:
        df: Processed DataFrame containing a ``RUL`` column.

    Returns:
        Tuple ``(X, y)`` where X is the feature DataFrame and y is the
        RUL Series.

    Raises:
        ValueError: If ``RUL`` column is missing.

    Example:
        >>> X, y = prepare_features_and_target(processed_df)
        >>> "engine_id" in X.columns
        False
    """
    if "RUL" not in df.columns:
        raise ValueError("DataFrame must contain a 'RUL' column. Run compute_rul() first.")

    feature_cols = [c for c in df.columns if c not in _IDENTIFIER_COLUMNS]
    X = df[feature_cols]
    y = df["RUL"]

    return X, y


# ── Processing Summary ────────────────────────────────────────────────


def get_processing_summary(
    df_before: pd.DataFrame, df_after: pd.DataFrame
) -> dict[str, Any]:
    """Compare DataFrame state before and after processing.

    Args:
        df_before: Raw DataFrame (before processing).
        df_after: Processed DataFrame (after processing).

    Returns:
        Dictionary summarizing changes: columns dropped, columns added,
        shape comparison.

    Example:
        >>> summary = get_processing_summary(raw_df, processed_df)
        >>> summary["columns_dropped"]
        ['sensor_1', 'sensor_5', ...]
    """
    before_cols = set(df_before.columns)
    after_cols = set(df_after.columns)

    return {
        "shape_before": df_before.shape,
        "shape_after": df_after.shape,
        "columns_dropped": sorted(before_cols - after_cols),
        "columns_added": sorted(after_cols - before_cols),
        "rows_removed": df_before.shape[0] - df_after.shape[0],
    }
