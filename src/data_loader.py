"""
Data Loader Module for CMAPSS FD001 Dataset.

This module handles loading, parsing, and validating the NASA CMAPSS
Turbofan Engine Degradation dataset (FD001 subset). The raw data files
are space-delimited text with no headers, and contain a trailing space
on each line that may create an extra NaN column during parsing.

Functions:
    load_dataset: Load a train/test data file into a DataFrame.
    load_rul: Load the true RUL values for test engines.
    validate_columns: Verify the DataFrame has the expected column schema.
    validate_data_integrity: Check for nulls, duplicates, and range issues.
    get_dataset_summary: Return a concise summary dictionary.

Column Schema (26 columns):
    engine_id, cycle, op_setting_1, op_setting_2, op_setting_3,
    sensor_1 through sensor_21

Sensor Physical Mappings (CMAPSS documentation):
    sensor_1  (T2)       : Total temperature at fan inlet
    sensor_2  (T24)      : Total temperature at LPC outlet
    sensor_3  (T30)      : Total temperature at HPC outlet
    sensor_4  (T50)      : Total temperature at LPT outlet
    sensor_5  (P2)       : Pressure at fan inlet
    sensor_6  (P15)      : Total pressure in bypass-duct
    sensor_7  (P30)      : Total pressure at HPC outlet
    sensor_8  (Nf)       : Physical fan speed
    sensor_9  (Nc)       : Physical core speed
    sensor_10 (epr)      : Engine pressure ratio (P50/P2)
    sensor_11 (Ps30)     : Static pressure at HPC outlet
    sensor_12 (phi)      : Ratio of fuel flow to Ps30
    sensor_13 (NRf)      : Corrected fan speed
    sensor_14 (NRc)      : Corrected core speed
    sensor_15 (BPR)      : Bypass ratio
    sensor_16 (farB)     : Burner fuel-air ratio
    sensor_17 (htBleed)  : Bleed enthalpy
    sensor_18 (Nf_dmd)   : Demanded fan speed
    sensor_19 (PCNfR_dmd): Demanded corrected fan speed
    sensor_20 (W31)      : HPT coolant bleed
    sensor_21 (W32)      : LPT coolant bleed
"""

import os
from typing import Any

import numpy as np
import pandas as pd


# ── Column Definitions ─────────────────────────────────────────────────

COLUMN_NAMES: list[str] = (
    ["engine_id", "cycle"]
    + [f"op_setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

EXPECTED_NUM_COLUMNS: int = 26

SENSOR_COLUMNS: list[str] = [f"sensor_{i}" for i in range(1, 22)]

OP_SETTING_COLUMNS: list[str] = [f"op_setting_{i}" for i in range(1, 4)]

# Mapping from sensor column name to physical symbol & description
SENSOR_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "sensor_1":  {"symbol": "T2",        "desc": "Total temperature at fan inlet"},
    "sensor_2":  {"symbol": "T24",       "desc": "Total temperature at LPC outlet"},
    "sensor_3":  {"symbol": "T30",       "desc": "Total temperature at HPC outlet"},
    "sensor_4":  {"symbol": "T50",       "desc": "Total temperature at LPT outlet"},
    "sensor_5":  {"symbol": "P2",        "desc": "Pressure at fan inlet"},
    "sensor_6":  {"symbol": "P15",       "desc": "Total pressure in bypass-duct"},
    "sensor_7":  {"symbol": "P30",       "desc": "Total pressure at HPC outlet"},
    "sensor_8":  {"symbol": "Nf",        "desc": "Physical fan speed"},
    "sensor_9":  {"symbol": "Nc",        "desc": "Physical core speed"},
    "sensor_10": {"symbol": "epr",       "desc": "Engine pressure ratio (P50/P2)"},
    "sensor_11": {"symbol": "Ps30",      "desc": "Static pressure at HPC outlet"},
    "sensor_12": {"symbol": "phi",       "desc": "Ratio of fuel flow to Ps30"},
    "sensor_13": {"symbol": "NRf",       "desc": "Corrected fan speed"},
    "sensor_14": {"symbol": "NRc",       "desc": "Corrected core speed"},
    "sensor_15": {"symbol": "BPR",       "desc": "Bypass ratio"},
    "sensor_16": {"symbol": "farB",      "desc": "Burner fuel-air ratio"},
    "sensor_17": {"symbol": "htBleed",   "desc": "Bleed enthalpy"},
    "sensor_18": {"symbol": "Nf_dmd",    "desc": "Demanded fan speed"},
    "sensor_19": {"symbol": "PCNfR_dmd", "desc": "Demanded corrected fan speed"},
    "sensor_20": {"symbol": "W31",       "desc": "HPT coolant bleed"},
    "sensor_21": {"symbol": "W32",       "desc": "LPT coolant bleed"},
}


# ── Loading Functions ──────────────────────────────────────────────────


def load_dataset(filepath: str) -> pd.DataFrame:
    """Load a CMAPSS train or test data file into a pandas DataFrame.

    The raw files are space-delimited with no header row and may contain
    a trailing space that creates an extra NaN column. This function
    handles that by dropping any all-NaN trailing columns.

    Args:
        filepath: Absolute or relative path to the .txt data file
                  (e.g., ``data/raw/train_FD001.txt``).

    Returns:
        DataFrame with 26 columns named according to ``COLUMN_NAMES``.

    Raises:
        FileNotFoundError: If *filepath* does not exist.
        ValueError: If the file cannot be parsed into the expected
                    26-column schema after cleanup.

    Example:
        >>> df = load_dataset("data/raw/train_FD001.txt")
        >>> df.shape[1]
        26
    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Dataset file not found: {filepath}")

    df = pd.read_csv(filepath, sep=r"\s+", header=None, engine="python")

    # Drop trailing NaN columns (caused by trailing whitespace in raw file)
    df.dropna(axis=1, how="all", inplace=True)

    if df.shape[1] != EXPECTED_NUM_COLUMNS:
        raise ValueError(
            f"Expected {EXPECTED_NUM_COLUMNS} columns after cleanup, "
            f"got {df.shape[1]}. File may not be a valid CMAPSS dataset."
        )

    df.columns = COLUMN_NAMES

    # Ensure integer types for identifier columns
    df["engine_id"] = df["engine_id"].astype(int)
    df["cycle"] = df["cycle"].astype(int)

    return df


def load_rul(filepath: str) -> pd.Series:
    """Load the true Remaining Useful Life values for test engines.

    The RUL file contains one integer per line — the true RUL for each
    test engine at its last recorded cycle.

    Args:
        filepath: Path to the RUL file (e.g., ``data/raw/RUL_FD001.txt``).

    Returns:
        A pandas Series of RUL values indexed from 1 (matching engine IDs).

    Raises:
        FileNotFoundError: If *filepath* does not exist.

    Example:
        >>> rul = load_rul("data/raw/RUL_FD001.txt")
        >>> rul.index[0]
        1
    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"RUL file not found: {filepath}")

    rul = pd.read_csv(filepath, sep=r"\s+", header=None, names=["RUL"])
    rul.index = rul.index + 1  # Engine IDs start at 1
    rul.index.name = "engine_id"
    return rul["RUL"]


# ── Validation Functions ───────────────────────────────────────────────


def validate_columns(df: pd.DataFrame) -> dict[str, Any]:
    """Verify that the DataFrame has the expected CMAPSS column schema.

    Args:
        df: DataFrame to validate.

    Returns:
        A dictionary with keys:
            - ``valid`` (bool): ``True`` if schema is correct.
            - ``expected`` (list[str]): Expected column names.
            - ``actual`` (list[str]): Actual column names.
            - ``missing`` (list[str]): Columns expected but absent.
            - ``extra`` (list[str]): Columns present but unexpected.

    Example:
        >>> result = validate_columns(df)
        >>> result["valid"]
        True
    """
    expected = set(COLUMN_NAMES)
    actual = set(df.columns.tolist())

    return {
        "valid": list(df.columns) == COLUMN_NAMES,
        "expected": COLUMN_NAMES,
        "actual": df.columns.tolist(),
        "missing": sorted(expected - actual),
        "extra": sorted(actual - expected),
    }


def validate_data_integrity(df: pd.DataFrame) -> dict[str, Any]:
    """Run integrity checks on a loaded CMAPSS DataFrame.

    Checks performed:
        1. No null/NaN values
        2. ``engine_id`` values are positive integers
        3. ``cycle`` values are positive integers
        4. Cycles are sequential (starting at 1) per engine
        5. No fully duplicated rows
        6. Sensor values are finite (no inf/-inf)

    Args:
        df: DataFrame to validate (must already have correct column names).

    Returns:
        A dictionary with a ``passed`` boolean and detailed results for
        each check.

    Example:
        >>> report = validate_data_integrity(df)
        >>> report["passed"]
        True
    """
    checks: dict[str, Any] = {}

    # 1. Null check
    null_counts = df.isnull().sum()
    total_nulls = int(null_counts.sum())
    checks["no_nulls"] = {
        "passed": total_nulls == 0,
        "total_nulls": total_nulls,
        "columns_with_nulls": null_counts[null_counts > 0].to_dict(),
    }

    # 2. engine_id positive
    if "engine_id" in df.columns:
        checks["engine_id_positive"] = {
            "passed": bool((df["engine_id"] > 0).all()),
            "min_value": int(df["engine_id"].min()),
            "max_value": int(df["engine_id"].max()),
            "unique_count": int(df["engine_id"].nunique()),
        }
    else:
        checks["engine_id_positive"] = {"passed": False, "error": "column missing"}

    # 3. cycle positive
    if "cycle" in df.columns:
        checks["cycle_positive"] = {
            "passed": bool((df["cycle"] > 0).all()),
            "min_value": int(df["cycle"].min()),
            "max_value": int(df["cycle"].max()),
        }
    else:
        checks["cycle_positive"] = {"passed": False, "error": "column missing"}

    # 4. Sequential cycles per engine
    if "engine_id" in df.columns and "cycle" in df.columns:
        non_sequential = []
        for eid, grp in df.groupby("engine_id"):
            cycles = grp["cycle"].values
            expected = np.arange(1, len(cycles) + 1)
            if not np.array_equal(cycles, expected):
                non_sequential.append(int(eid))
        checks["sequential_cycles"] = {
            "passed": len(non_sequential) == 0,
            "non_sequential_engines": non_sequential[:10],  # limit output
        }
    else:
        checks["sequential_cycles"] = {"passed": False, "error": "columns missing"}

    # 5. No full duplicate rows
    dup_count = int(df.duplicated().sum())
    checks["no_duplicates"] = {
        "passed": dup_count == 0,
        "duplicate_count": dup_count,
    }

    # 6. Finite sensor values (no inf)
    sensor_cols = [c for c in SENSOR_COLUMNS if c in df.columns]
    if sensor_cols:
        inf_mask = ~np.isfinite(df[sensor_cols].values)
        inf_count = int(inf_mask.sum())
        checks["finite_sensors"] = {
            "passed": inf_count == 0,
            "infinite_count": inf_count,
        }
    else:
        checks["finite_sensors"] = {"passed": False, "error": "no sensor columns"}

    # Overall
    all_passed = all(c["passed"] for c in checks.values())
    return {"passed": all_passed, "checks": checks}


# ── Summary Function ───────────────────────────────────────────────────


def get_dataset_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Return a concise summary of a loaded CMAPSS DataFrame.

    Args:
        df: DataFrame with CMAPSS column schema.

    Returns:
        Dictionary containing:
            - ``num_rows``: Total number of rows.
            - ``num_columns``: Number of columns.
            - ``num_engines``: Number of unique engines.
            - ``num_sensors``: Number of sensor columns present.
            - ``avg_cycles_per_engine``: Mean lifecycle length.
            - ``min_cycles``: Shortest engine lifecycle.
            - ``max_cycles``: Longest engine lifecycle.
            - ``dtypes``: Column dtype summary.

    Example:
        >>> summary = get_dataset_summary(df)
        >>> summary["num_engines"]
        100
    """
    cycles_per_engine = df.groupby("engine_id")["cycle"].max()

    return {
        "num_rows": int(df.shape[0]),
        "num_columns": int(df.shape[1]),
        "num_engines": int(df["engine_id"].nunique()),
        "num_sensors": len([c for c in SENSOR_COLUMNS if c in df.columns]),
        "avg_cycles_per_engine": round(float(cycles_per_engine.mean()), 1),
        "min_cycles": int(cycles_per_engine.min()),
        "max_cycles": int(cycles_per_engine.max()),
        "dtypes": df.dtypes.astype(str).to_dict(),
    }
