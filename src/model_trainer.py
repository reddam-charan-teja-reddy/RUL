"""
Trains and evaluates a Random Forest model for RUL prediction.

Includes functions for training, evaluation, feature importance,
and saving/loading models.
"""

import os
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Training


def train_model(
    X_train: pd.DataFrame | np.ndarray,
    y_train: pd.Series | np.ndarray,
    n_estimators: int = 100,
    random_state: int = 42,
    **kwargs: Any,
) -> RandomForestRegressor:
    """Train a RandomForestRegressor on the provided training data.

    Args:
        X_train: Feature matrix (n_samples, n_features).
        y_train: Target RUL values (n_samples,).
        n_estimators: Number of trees in the forest.  Default 100.
        random_state: Seed for reproducibility.  Default 42.
        **kwargs: Additional keyword arguments passed to
                  ``RandomForestRegressor``.

    Returns:
        A fitted ``RandomForestRegressor`` instance.

    """
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
        **kwargs,
    )
    model.fit(X_train, y_train)
    return model


# Evaluation


def evaluate_model(
    model: RandomForestRegressor,
    X_test: pd.DataFrame | np.ndarray,
    y_test: pd.Series | np.ndarray,
) -> dict[str, float]:
    """Evaluate model performance on test data.

    Computes three regression metrics:
        - **RMSE** – Root Mean Squared Error (penalises large errors).
        - **MAE** – Mean Absolute Error (average magnitude of error).
        - **R²** – Coefficient of determination (variance explained).

    Args:
        model: A fitted regression model with a ``predict`` method.
        X_test: Test feature matrix.
        y_test: True RUL values for test data.

    Returns:
        Dictionary with keys ``rmse``, ``mae``, ``r2``.

    """
    y_pred = model.predict(X_test)

    return {
        "rmse": round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 4),
        "mae": round(float(mean_absolute_error(y_test, y_pred)), 4),
        "r2": round(float(r2_score(y_test, y_pred)), 4),
    }


# Feature Importance


def get_feature_importance(
    model: RandomForestRegressor,
    feature_names: list[str],
) -> pd.DataFrame:
    """Extract and sort feature importances from a fitted model.

    Uses the Gini-importance (mean decrease in impurity) computed by
    ``RandomForestRegressor``.

    Args:
        model: A fitted ``RandomForestRegressor``.
        feature_names: List of feature column names matching the order
                       used during training.

    Returns:
        DataFrame with columns ``feature`` and ``importance``, sorted
        descending by importance.


    """
    if len(feature_names) != model.n_features_in_:
        raise ValueError(
            f"feature_names length ({len(feature_names)}) does not match "
            f"model features ({model.n_features_in_})."
        )

    importance_df = pd.DataFrame(
        {"feature": feature_names, "importance": model.feature_importances_}
    )
    importance_df = importance_df.sort_values("importance", ascending=False).reset_index(
        drop=True
    )

    return importance_df


# Predictions


def get_predictions(
    model: RandomForestRegressor,
    X: pd.DataFrame | np.ndarray,
) -> np.ndarray:
    """Generate RUL predictions from a fitted model.

    Args:
        model: A fitted regression model.
        X: Feature matrix.

    Returns:
        NumPy array of predicted RUL values.

    """
    return model.predict(X)


# Persistence


def save_model(model: RandomForestRegressor, filepath: str) -> None:
    """Serialize a trained model to disk via joblib.

    Creates parent directories if they do not exist.

    Args:
        model: The model to save.
        filepath: Destination path (e.g., ``models/rf_rul_model.joblib``).

    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(model, filepath)


def load_model(filepath: str) -> RandomForestRegressor:
    """Load a serialized model from disk.

    Args:
        filepath: Path to the saved model file.

    Returns:
        The deserialized model object.


    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Model file not found: {filepath}")
    return joblib.load(filepath)
