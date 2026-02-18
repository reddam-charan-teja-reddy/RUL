"""
Tests for the anomaly_detector module.

Covers:
    - Z-score anomaly flagging
    - Anomaly summary statistics
    - Engine-level anomaly queries
"""

import numpy as np
import pandas as pd
import pytest

from src.anomaly_detector import (
    detect_anomalies_zscore,
    get_anomalous_engines,
    get_anomaly_details,
    get_anomaly_summary,
)
from src.data_loader import SENSOR_COLUMNS


# ── Anomaly Detection Tests ──────────────────────────────────────────


class TestDetectAnomalies:
    """Tests for detect_anomalies_zscore()."""

    def test_adds_anomaly_flag(self, sample_train_df):
        """is_anomaly column is added to the DataFrame."""
        result = detect_anomalies_zscore(sample_train_df, threshold=3.0)
        assert "is_anomaly" in result.columns

    def test_adds_max_zscore(self, sample_train_df):
        """max_zscore column is added to the DataFrame."""
        result = detect_anomalies_zscore(sample_train_df, threshold=3.0)
        assert "max_zscore" in result.columns

    def test_flag_is_boolean(self, sample_train_df):
        """is_anomaly column is boolean type."""
        result = detect_anomalies_zscore(sample_train_df, threshold=3.0)
        assert result["is_anomaly"].dtype == bool

    def test_clean_data_few_anomalies(self, sample_train_df):
        """Normal data should have few/no anomalies at threshold=3."""
        result = detect_anomalies_zscore(sample_train_df, threshold=3.0)
        # With only 12 rows of small random data, high z-scores are unlikely
        anomaly_rate = result["is_anomaly"].mean()
        assert anomaly_rate < 0.5  # Less than 50% should be anomalies

    def test_detects_injected_anomalies(self, sample_train_df):
        """Extreme values are correctly flagged."""
        bad_df = sample_train_df.copy()
        # Inject an extreme outlier
        bad_df.loc[0, "sensor_2"] = 99999.0
        result = detect_anomalies_zscore(bad_df, columns=["sensor_2"], threshold=3.0)
        assert result.loc[0, "is_anomaly"] == True

    def test_lower_threshold_more_anomalies(self, sample_train_df):
        """Lower threshold produces more anomalies."""
        high = detect_anomalies_zscore(sample_train_df, threshold=5.0)
        low = detect_anomalies_zscore(sample_train_df, threshold=1.0)
        assert low["is_anomaly"].sum() >= high["is_anomaly"].sum()

    def test_original_not_modified(self, sample_train_df):
        """Original DataFrame is not modified."""
        original_cols = set(sample_train_df.columns)
        detect_anomalies_zscore(sample_train_df, threshold=3.0)
        assert set(sample_train_df.columns) == original_cols

    def test_no_sensor_columns_raises(self):
        """Raises ValueError when no valid sensor columns exist."""
        df = pd.DataFrame({"engine_id": [1], "cycle": [1], "x": [5]})
        with pytest.raises(ValueError, match="No valid sensor columns"):
            detect_anomalies_zscore(df, columns=[])


# ── Anomaly Summary Tests ────────────────────────────────────────────


class TestAnomalySummary:
    """Tests for get_anomaly_summary()."""

    def test_summary_keys(self, sample_train_df):
        """Summary has all expected keys."""
        flagged = detect_anomalies_zscore(sample_train_df, threshold=3.0)
        summary = get_anomaly_summary(flagged)
        expected_keys = {
            "total_rows", "total_anomalies", "anomaly_percentage",
            "engines_with_anomalies", "anomalies_per_engine",
        }
        assert expected_keys == set(summary.keys())

    def test_total_rows_correct(self, sample_train_df):
        """Total rows matches input length."""
        flagged = detect_anomalies_zscore(sample_train_df, threshold=3.0)
        summary = get_anomaly_summary(flagged)
        assert summary["total_rows"] == len(sample_train_df)

    def test_missing_flag_raises(self, sample_train_df):
        """Raises ValueError when is_anomaly column is missing."""
        with pytest.raises(ValueError, match="is_anomaly"):
            get_anomaly_summary(sample_train_df)


# ── Anomalous Engines Tests ─────────────────────────────────────────


class TestAnomalousEngines:
    """Tests for get_anomalous_engines()."""

    def test_returns_sorted_list(self, sample_train_df):
        """Returns a sorted list of engine IDs."""
        flagged = detect_anomalies_zscore(sample_train_df, threshold=1.0)
        result = get_anomalous_engines(flagged, min_anomalies=1)
        assert isinstance(result, list)
        assert result == sorted(result)

    def test_high_threshold_no_engines(self, sample_train_df):
        """With very high min_anomalies, no engines should qualify."""
        flagged = detect_anomalies_zscore(sample_train_df, threshold=3.0)
        result = get_anomalous_engines(flagged, min_anomalies=9999)
        assert result == []


# ── Anomaly Details Tests ─────────────────────────────────────────────


class TestAnomalyDetails:
    """Tests for get_anomaly_details()."""

    def test_returns_dataframe(self, sample_train_df):
        """Returns a DataFrame."""
        flagged = detect_anomalies_zscore(sample_train_df, threshold=3.0)
        result = get_anomaly_details(flagged, engine_id=1)
        assert isinstance(result, pd.DataFrame)

    def test_only_anomalous_rows(self, sample_train_df):
        """All returned rows are anomalous."""
        bad_df = sample_train_df.copy()
        bad_df.loc[0, "sensor_2"] = 99999.0  # Inject anomaly for engine 1
        flagged = detect_anomalies_zscore(bad_df, columns=["sensor_2"], threshold=3.0)
        result = get_anomaly_details(flagged, engine_id=1)
        if not result.empty:
            assert result["is_anomaly"].all()

    def test_empty_for_nonexistent_engine(self, sample_train_df):
        """Returns empty DataFrame for non-existent engine."""
        flagged = detect_anomalies_zscore(sample_train_df, threshold=3.0)
        result = get_anomaly_details(flagged, engine_id=9999)
        assert result.empty
