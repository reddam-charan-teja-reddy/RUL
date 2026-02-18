"""
Tests for the model_trainer module.

Covers:
    - Model training
    - Evaluation metrics
    - Feature importance extraction
    - Model save/load persistence
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor

from src.model_trainer import (
    evaluate_model,
    get_feature_importance,
    get_predictions,
    load_model,
    save_model,
    train_model,
)
from src.preprocessor import compute_rul, prepare_features_and_target


# ── Helper Fixture ────────────────────────────────────────────────────


@pytest.fixture
def trained_model_and_data(sample_train_df):
    """Train a model on the sample data and return model, X, y."""
    df_rul = compute_rul(sample_train_df, clip_limit=None)
    X, y = prepare_features_and_target(df_rul)
    model = train_model(X, y, n_estimators=10, random_state=42)
    return model, X, y


# ── Training Tests ────────────────────────────────────────────────────


class TestTrainModel:
    """Tests for train_model()."""

    def test_returns_model(self, trained_model_and_data):
        """Returns a fitted RandomForestRegressor."""
        model, _, _ = trained_model_and_data
        assert isinstance(model, RandomForestRegressor)

    def test_model_is_fitted(self, trained_model_and_data):
        """Model has been fitted (has n_features_in_ attribute)."""
        model, X, _ = trained_model_and_data
        assert hasattr(model, "n_features_in_")
        assert model.n_features_in_ == X.shape[1]

    def test_can_predict(self, trained_model_and_data):
        """Fitted model can generate predictions."""
        model, X, _ = trained_model_and_data
        preds = model.predict(X)
        assert len(preds) == X.shape[0]


# ── Evaluation Tests ──────────────────────────────────────────────────


class TestEvaluateModel:
    """Tests for evaluate_model()."""

    def test_has_rmse(self, trained_model_and_data):
        """Metrics dict contains 'rmse'."""
        model, X, y = trained_model_and_data
        metrics = evaluate_model(model, X, y)
        assert "rmse" in metrics

    def test_has_mae(self, trained_model_and_data):
        """Metrics dict contains 'mae'."""
        model, X, y = trained_model_and_data
        metrics = evaluate_model(model, X, y)
        assert "mae" in metrics

    def test_has_r2(self, trained_model_and_data):
        """Metrics dict contains 'r2'."""
        model, X, y = trained_model_and_data
        metrics = evaluate_model(model, X, y)
        assert "r2" in metrics

    def test_rmse_non_negative(self, trained_model_and_data):
        """RMSE is non-negative."""
        model, X, y = trained_model_and_data
        metrics = evaluate_model(model, X, y)
        assert metrics["rmse"] >= 0

    def test_r2_reasonable(self, trained_model_and_data):
        """R² on training data should be positive (model learns)."""
        model, X, y = trained_model_and_data
        metrics = evaluate_model(model, X, y)
        # On training data, R² should be high (model memorises small data)
        assert metrics["r2"] > 0


# ── Feature Importance Tests ─────────────────────────────────────────


class TestFeatureImportance:
    """Tests for get_feature_importance()."""

    def test_returns_dataframe(self, trained_model_and_data):
        """Returns a DataFrame."""
        model, X, _ = trained_model_and_data
        result = get_feature_importance(model, X.columns.tolist())
        assert isinstance(result, pd.DataFrame)

    def test_correct_length(self, trained_model_and_data):
        """Feature importance length matches feature count."""
        model, X, _ = trained_model_and_data
        result = get_feature_importance(model, X.columns.tolist())
        assert len(result) == X.shape[1]

    def test_sums_to_one(self, trained_model_and_data):
        """Feature importances sum to approximately 1.0."""
        model, X, _ = trained_model_and_data
        result = get_feature_importance(model, X.columns.tolist())
        assert abs(result["importance"].sum() - 1.0) < 1e-6

    def test_sorted_descending(self, trained_model_and_data):
        """Features are sorted by importance descending."""
        model, X, _ = trained_model_and_data
        result = get_feature_importance(model, X.columns.tolist())
        importances = result["importance"].values
        assert all(importances[i] >= importances[i+1] for i in range(len(importances)-1))

    def test_wrong_length_raises(self, trained_model_and_data):
        """Raises ValueError if feature_names length mismatches."""
        model, _, _ = trained_model_and_data
        with pytest.raises(ValueError, match="feature_names length"):
            get_feature_importance(model, ["a", "b"])


# ── Predictions Tests ─────────────────────────────────────────────────


class TestGetPredictions:
    """Tests for get_predictions()."""

    def test_prediction_shape(self, trained_model_and_data):
        """Predictions have the correct shape."""
        model, X, _ = trained_model_and_data
        preds = get_predictions(model, X)
        assert preds.shape[0] == X.shape[0]

    def test_predictions_are_numeric(self, trained_model_and_data):
        """Predictions are numeric."""
        model, X, _ = trained_model_and_data
        preds = get_predictions(model, X)
        assert np.issubdtype(preds.dtype, np.number)


# ── Persistence Tests ─────────────────────────────────────────────────


class TestPersistence:
    """Tests for save_model() and load_model()."""

    def test_save_and_load(self, trained_model_and_data, tmp_model_path):
        """Saved model can be loaded and produces same predictions."""
        model, X, _ = trained_model_and_data
        preds_original = model.predict(X)

        save_model(model, tmp_model_path)
        loaded = load_model(tmp_model_path)
        preds_loaded = loaded.predict(X)

        np.testing.assert_array_almost_equal(preds_original, preds_loaded)

    def test_load_missing_raises(self):
        """Raises FileNotFoundError for missing model file."""
        with pytest.raises(FileNotFoundError):
            load_model("nonexistent_model.joblib")
