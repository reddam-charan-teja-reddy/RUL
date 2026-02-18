"""
Shared pytest fixtures for the Engine RUL test suite.

Provides synthetic DataFrames that mimic the structure of CMAPSS FD001
data, allowing tests to run without the actual dataset files.
"""

import numpy as np
import pandas as pd
import pytest

from src.data_loader import COLUMN_NAMES, SENSOR_COLUMNS


@pytest.fixture(scope="session")
def sample_train_df() -> pd.DataFrame:
    """Create a small synthetic training DataFrame (3 engines).

    Engine 1: 5 cycles, Engine 2: 4 cycles, Engine 3: 3 cycles.
    Sensor values are random but reproducible.
    """
    np.random.seed(42)
    rows = []

    engines = {1: 5, 2: 4, 3: 3}
    for eid, n_cycles in engines.items():
        for cycle in range(1, n_cycles + 1):
            row = {"engine_id": eid, "cycle": cycle}
            # Operational settings
            row["op_setting_1"] = round(np.random.uniform(-0.01, 0.01), 4)
            row["op_setting_2"] = round(np.random.uniform(-0.001, 0.001), 5)
            row["op_setting_3"] = 100.0  # constant in FD001
            # Sensor values (simulate increasing degradation)
            for i in range(1, 22):
                base = 500 + i * 10
                noise = np.random.normal(0, 2)
                degradation = cycle * 0.5 * (i % 5)  # some sensors degrade
                row[f"sensor_{i}"] = round(base + noise + degradation, 4)
            rows.append(row)

    df = pd.DataFrame(rows, columns=COLUMN_NAMES)
    df["engine_id"] = df["engine_id"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    return df


@pytest.fixture(scope="session")
def sample_test_df() -> pd.DataFrame:
    """Create a small synthetic test DataFrame (3 engines, partial runs)."""
    np.random.seed(99)
    rows = []
    engines = {1: 3, 2: 2, 3: 4}
    for eid, n_cycles in engines.items():
        for cycle in range(1, n_cycles + 1):
            row = {"engine_id": eid, "cycle": cycle}
            row["op_setting_1"] = round(np.random.uniform(-0.01, 0.01), 4)
            row["op_setting_2"] = round(np.random.uniform(-0.001, 0.001), 5)
            row["op_setting_3"] = 100.0
            for i in range(1, 22):
                base = 500 + i * 10
                noise = np.random.normal(0, 2)
                row[f"sensor_{i}"] = round(base + noise, 4)
            rows.append(row)

    df = pd.DataFrame(rows, columns=COLUMN_NAMES)
    df["engine_id"] = df["engine_id"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    return df


@pytest.fixture(scope="session")
def sample_rul_series() -> pd.Series:
    """Synthetic RUL values for 3 test engines."""
    rul = pd.Series([50, 30, 20], index=[1, 2, 3], name="RUL")
    rul.index.name = "engine_id"
    return rul


@pytest.fixture
def sample_train_with_rul(sample_train_df) -> pd.DataFrame:
    """Training DataFrame with RUL computed."""
    from src.preprocessor import compute_rul
    return compute_rul(sample_train_df, clip_limit=None)


@pytest.fixture
def tmp_model_path(tmp_path):
    """Temporary path for saving/loading models."""
    return str(tmp_path / "test_model.joblib")


@pytest.fixture
def tmp_data_dir(tmp_path, sample_train_df):
    """Write a synthetic data file to a temp directory for load tests."""
    filepath = tmp_path / "train_test.txt"
    # Write space-delimited with no header (mimicking CMAPSS format)
    sample_train_df.to_csv(filepath, sep=" ", header=False, index=False)
    return str(filepath)
