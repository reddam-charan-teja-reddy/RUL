"""
Tests for the data_loader module.

Covers:
    - File loading and parsing
    - Column schema validation
    - Data integrity checks
    - Dataset summary generation
"""

import numpy as np
import pandas as pd
import pytest

from src.data_loader import (
    COLUMN_NAMES,
    EXPECTED_NUM_COLUMNS,
    SENSOR_COLUMNS,
    get_dataset_summary,
    load_dataset,
    load_rul,
    validate_columns,
    validate_data_integrity,
)


# ── Load Dataset Tests ────────────────────────────────────────────────


class TestLoadDataset:
    """Tests for load_dataset()."""

    def test_load_returns_dataframe(self, tmp_data_dir):
        """Loaded result is a pandas DataFrame."""
        df = load_dataset(tmp_data_dir)
        assert isinstance(df, pd.DataFrame)

    def test_load_correct_columns(self, tmp_data_dir):
        """DataFrame has exactly 26 columns with expected names."""
        df = load_dataset(tmp_data_dir)
        assert df.shape[1] == EXPECTED_NUM_COLUMNS
        assert list(df.columns) == COLUMN_NAMES

    def test_load_correct_shape(self, tmp_data_dir):
        """DataFrame is non-empty with expected row count."""
        df = load_dataset(tmp_data_dir)
        assert df.shape[0] > 0
        # 3 engines: 5 + 4 + 3 = 12 rows
        assert df.shape[0] == 12

    def test_load_file_not_found(self):
        """Raises FileNotFoundError for missing file."""
        with pytest.raises(FileNotFoundError):
            load_dataset("nonexistent_file.txt")

    def test_engine_id_is_int(self, tmp_data_dir):
        """engine_id column should be integer type."""
        df = load_dataset(tmp_data_dir)
        assert pd.api.types.is_integer_dtype(df["engine_id"])

    def test_cycle_is_int(self, tmp_data_dir):
        """cycle column should be integer type."""
        df = load_dataset(tmp_data_dir)
        assert pd.api.types.is_integer_dtype(df["cycle"])


# ── Load RUL Tests ────────────────────────────────────────────────────


class TestLoadRul:
    """Tests for load_rul()."""

    def test_load_rul_returns_series(self, tmp_path):
        """RUL loads as a pandas Series."""
        rul_file = tmp_path / "rul_test.txt"
        rul_file.write_text("50\n30\n20\n")
        result = load_rul(str(rul_file))
        assert isinstance(result, pd.Series)

    def test_load_rul_index_starts_at_1(self, tmp_path):
        """RUL Series index starts at 1 (matching engine IDs)."""
        rul_file = tmp_path / "rul_test.txt"
        rul_file.write_text("50\n30\n")
        result = load_rul(str(rul_file))
        assert result.index[0] == 1
        assert result.index[-1] == 2

    def test_load_rul_values(self, tmp_path):
        """RUL values match file contents."""
        rul_file = tmp_path / "rul_test.txt"
        rul_file.write_text("50\n30\n20\n")
        result = load_rul(str(rul_file))
        assert list(result.values) == [50, 30, 20]

    def test_load_rul_file_not_found(self):
        """Raises FileNotFoundError for missing file."""
        with pytest.raises(FileNotFoundError):
            load_rul("nonexistent_rul.txt")


# ── Column Validation Tests ──────────────────────────────────────────


class TestValidateColumns:
    """Tests for validate_columns()."""

    def test_valid_columns(self, sample_train_df):
        """Valid DataFrame passes column validation."""
        result = validate_columns(sample_train_df)
        assert result["valid"] is True
        assert result["missing"] == []
        assert result["extra"] == []

    def test_invalid_columns(self, sample_train_df):
        """DataFrame with renamed columns fails validation."""
        bad_df = sample_train_df.rename(columns={"sensor_1": "bad_col"})
        result = validate_columns(bad_df)
        assert result["valid"] is False
        assert "sensor_1" in result["missing"]
        assert "bad_col" in result["extra"]

    def test_missing_column(self, sample_train_df):
        """DataFrame with a dropped column fails validation."""
        bad_df = sample_train_df.drop(columns=["sensor_21"])
        result = validate_columns(bad_df)
        assert result["valid"] is False
        assert "sensor_21" in result["missing"]


# ── Data Integrity Tests ─────────────────────────────────────────────


class TestValidateDataIntegrity:
    """Tests for validate_data_integrity()."""

    def test_clean_data_passes(self, sample_train_df):
        """Clean synthetic data passes all integrity checks."""
        result = validate_data_integrity(sample_train_df)
        assert result["passed"] is True

    def test_detects_nulls(self, sample_train_df):
        """Injected NaN values are detected."""
        bad_df = sample_train_df.copy()
        bad_df.loc[0, "sensor_1"] = np.nan
        result = validate_data_integrity(bad_df)
        assert result["checks"]["no_nulls"]["passed"] is False

    def test_detects_duplicates(self, sample_train_df):
        """Duplicate rows are detected."""
        bad_df = pd.concat([sample_train_df, sample_train_df.iloc[:1]], ignore_index=True)
        result = validate_data_integrity(bad_df)
        assert result["checks"]["no_duplicates"]["passed"] is False

    def test_engine_id_positive(self, sample_train_df):
        """engine_id positivity check passes for valid data."""
        result = validate_data_integrity(sample_train_df)
        assert result["checks"]["engine_id_positive"]["passed"] is True

    def test_sequential_cycles(self, sample_train_df):
        """Sequential cycle check passes for valid data."""
        result = validate_data_integrity(sample_train_df)
        assert result["checks"]["sequential_cycles"]["passed"] is True


# ── Dataset Summary Tests ─────────────────────────────────────────────


class TestGetDatasetSummary:
    """Tests for get_dataset_summary()."""

    def test_summary_keys(self, sample_train_df):
        """Summary contains all expected keys."""
        summary = get_dataset_summary(sample_train_df)
        expected_keys = {
            "num_rows", "num_columns", "num_engines",
            "num_sensors", "avg_cycles_per_engine",
            "min_cycles", "max_cycles", "dtypes",
        }
        assert expected_keys == set(summary.keys())

    def test_summary_engine_count(self, sample_train_df):
        """engine count matches fixture data."""
        summary = get_dataset_summary(sample_train_df)
        assert summary["num_engines"] == 3

    def test_summary_row_count(self, sample_train_df):
        """Row count matches fixture data (5+4+3 = 12)."""
        summary = get_dataset_summary(sample_train_df)
        assert summary["num_rows"] == 12

    def test_summary_sensor_count(self, sample_train_df):
        """Sensor count is 21."""
        summary = get_dataset_summary(sample_train_df)
        assert summary["num_sensors"] == 21
