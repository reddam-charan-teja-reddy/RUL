"""
Tests for the preprocessor module.

Covers:
    - RUL computation correctness
    - Low-variance sensor identification
    - Feature normalization
    - Feature/target splitting
"""

import numpy as np
import pandas as pd
import pytest

from src.preprocessor import (
    compute_rul,
    drop_low_variance,
    identify_low_variance_sensors,
    normalize_features,
    prepare_features_and_target,
    get_processing_summary,
)


# ── RUL Computation Tests ────────────────────────────────────────────


class TestComputeRul:
    """Tests for compute_rul()."""

    def test_rul_column_added(self, sample_train_df):
        """RUL column is present after computation."""
        result = compute_rul(sample_train_df, clip_limit=None)
        assert "RUL" in result.columns

    def test_last_cycle_is_zero(self, sample_train_df):
        """Last cycle of each engine has RUL = 0."""
        result = compute_rul(sample_train_df, clip_limit=None)
        for eid in result["engine_id"].unique():
            engine_data = result[result["engine_id"] == eid]
            last_rul = engine_data.loc[engine_data["cycle"].idxmax(), "RUL"]
            assert last_rul == 0

    def test_rul_correctness(self, sample_train_df):
        """RUL values are correct for known data."""
        result = compute_rul(sample_train_df, clip_limit=None)
        # Engine 1 has 5 cycles: RUL should be [4, 3, 2, 1, 0]
        engine1 = result[result["engine_id"] == 1].sort_values("cycle")
        assert list(engine1["RUL"]) == [4, 3, 2, 1, 0]

    def test_rul_clipping(self, sample_train_df):
        """RUL values are clipped when clip_limit is set."""
        result = compute_rul(sample_train_df, clip_limit=2)
        assert result["RUL"].max() <= 2

    def test_rul_no_clipping(self, sample_train_df):
        """RUL values are not clipped when clip_limit is None."""
        result = compute_rul(sample_train_df, clip_limit=None)
        # Engine 1 has max RUL=4, which would be clipped at 2 if clipping were on
        engine1 = result[result["engine_id"] == 1]
        assert engine1["RUL"].max() == 4

    def test_missing_columns_raises(self):
        """Raises ValueError if engine_id or cycle is missing."""
        bad_df = pd.DataFrame({"x": [1, 2]})
        with pytest.raises(ValueError, match="engine_id"):
            compute_rul(bad_df)

    def test_original_not_modified(self, sample_train_df):
        """Original DataFrame is not modified."""
        original_cols = list(sample_train_df.columns)
        compute_rul(sample_train_df, clip_limit=None)
        assert list(sample_train_df.columns) == original_cols


# ── Low-Variance Tests ───────────────────────────────────────────────


class TestLowVariance:
    """Tests for identify_low_variance_sensors() and drop_low_variance()."""

    def test_identify_returns_list(self, sample_train_df):
        """Returns a list of column names."""
        result = identify_low_variance_sensors(sample_train_df, threshold=0.01)
        assert isinstance(result, list)

    def test_constant_column_detected(self, sample_train_df):
        """op_setting_3 (constant 100.0) should be detected."""
        result = identify_low_variance_sensors(
            sample_train_df, threshold=0.01,
            columns=["op_setting_3"],
        )
        assert "op_setting_3" in result

    def test_drop_removes_columns(self, sample_train_df):
        """Specified columns are removed from DataFrame."""
        result = drop_low_variance(sample_train_df, ["sensor_1", "op_setting_3"])
        assert "sensor_1" not in result.columns
        assert "op_setting_3" not in result.columns
        # Other columns still present
        assert "engine_id" in result.columns

    def test_drop_ignores_missing_columns(self, sample_train_df):
        """Dropping non-existent columns does not raise."""
        result = drop_low_variance(sample_train_df, ["nonexistent_col"])
        assert result.shape == sample_train_df.shape


# ── Normalization Tests ──────────────────────────────────────────────


class TestNormalization:
    """Tests for normalize_features()."""

    def test_normalized_range(self, sample_train_df):
        """Normalized values fall within [0, 1]."""
        cols = ["sensor_2", "sensor_3", "sensor_4"]
        result, scaler = normalize_features(sample_train_df, columns=cols)
        for col in cols:
            assert result[col].min() >= -1e-9  # Allow tiny float imprecision
            assert result[col].max() <= 1.0 + 1e-9

    def test_scaler_returned(self, sample_train_df):
        """A fitted MinMaxScaler is returned."""
        from sklearn.preprocessing import MinMaxScaler
        _, scaler = normalize_features(sample_train_df, columns=["sensor_2"])
        assert isinstance(scaler, MinMaxScaler)

    def test_reuse_scaler(self, sample_train_df, sample_test_df):
        """Using a pre-fitted scaler on test data works."""
        cols = ["sensor_2", "sensor_3"]
        _, scaler = normalize_features(sample_train_df, columns=cols)
        result, _ = normalize_features(sample_test_df, columns=cols, scaler=scaler)
        # Test data may exceed [0, 1] range since it wasn't fitted on test data
        assert result.shape[0] == sample_test_df.shape[0]


# ── Feature/Target Split Tests ───────────────────────────────────────


class TestPrepareFeatures:
    """Tests for prepare_features_and_target()."""

    def test_excludes_identifiers(self, sample_train_with_rul):
        """engine_id, cycle, and RUL are not in feature matrix."""
        X, y = prepare_features_and_target(sample_train_with_rul)
        assert "engine_id" not in X.columns
        assert "cycle" not in X.columns
        assert "RUL" not in X.columns

    def test_target_is_rul(self, sample_train_with_rul):
        """Target y is the RUL column."""
        _, y = prepare_features_and_target(sample_train_with_rul)
        assert y.name == "RUL"

    def test_shapes_compatible(self, sample_train_with_rul):
        """X and y have the same number of rows."""
        X, y = prepare_features_and_target(sample_train_with_rul)
        assert X.shape[0] == len(y)

    def test_missing_rul_raises(self, sample_train_df):
        """Raises ValueError if RUL column is missing."""
        with pytest.raises(ValueError, match="RUL"):
            prepare_features_and_target(sample_train_df)


# ── Processing Summary Tests ─────────────────────────────────────────


class TestProcessingSummary:
    """Tests for get_processing_summary()."""

    def test_summary_has_keys(self, sample_train_df):
        """Summary dict has expected keys."""
        after = drop_low_variance(sample_train_df, ["sensor_1"])
        summary = get_processing_summary(sample_train_df, after)
        assert "shape_before" in summary
        assert "shape_after" in summary
        assert "columns_dropped" in summary
        assert "columns_added" in summary

    def test_detects_dropped_columns(self, sample_train_df):
        """Dropped columns are reported correctly."""
        after = drop_low_variance(sample_train_df, ["sensor_1", "sensor_5"])
        summary = get_processing_summary(sample_train_df, after)
        assert "sensor_1" in summary["columns_dropped"]
        assert "sensor_5" in summary["columns_dropped"]
