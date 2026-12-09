"""Standalone inference module for Used Car Price Prediction.

Completely independent of training modules and the original CSV dataset.
Designed for direct drop-in integration with Tkinter, PyQt, Flask, FastAPI, or CLI apps.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "used_car_model.joblib"

DEFAULT_FEATURE_COLUMNS = [
    "Car_Name",
    "Year",
    "Present_Price",
    "Kms_Driven",
    "Fuel_Type",
    "Seller_Type",
    "Transmission",
    "Owner",
]
DEFAULT_NUMERIC_FEATURES = ["Year", "Present_Price", "Kms_Driven", "Owner"]
DEFAULT_CATEGORICAL_FEATURES = ["Car_Name", "Fuel_Type", "Seller_Type", "Transmission"]

# In-memory cache prevents repeated disk I/O during GUI interactions or API traffic
_MODEL_CACHE: dict[Path, dict[str, Any]] = {}


def load_model_artifact(model_path: str | Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Load and cache the saved pipeline artifact from disk."""
    resolved_path = Path(model_path).resolve()
    if resolved_path in _MODEL_CACHE:
        return _MODEL_CACHE[resolved_path]

    if not resolved_path.exists():
        raise FileNotFoundError(
            f"Saved model file not found at '{resolved_path}'. "
            "Run 'python train.py' first to train and save the model."
        )

    loaded = joblib.load(resolved_path)

    # Support both structured artifact dicts and raw sklearn Pipelines gracefully
    if isinstance(loaded, dict) and "pipeline" in loaded:
        artifact = loaded
    elif hasattr(loaded, "predict"):
        artifact = {
            "pipeline": loaded,
            "feature_columns": DEFAULT_FEATURE_COLUMNS,
            "numeric_features": DEFAULT_NUMERIC_FEATURES,
            "categorical_features": DEFAULT_CATEGORICAL_FEATURES,
            "metadata": {},
        }
    else:
        raise ValueError(
            f"Unsupported model artifact format in '{resolved_path}'. "
            "Expected a dict containing 'pipeline' or an sklearn Pipeline."
        )

    _MODEL_CACHE[resolved_path] = artifact
    return artifact


def clear_model_cache() -> None:
    """Clear the cached model from memory (useful after retraining/hot-reloading)."""
    _MODEL_CACHE.clear()


def get_model_metadata(model_path: str | Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Return saved model metadata (metrics, valid dropdown categories, numeric ranges).

    Useful for populating GUI dropdown menus and input validation bounds dynamically.
    """
    artifact = load_model_artifact(model_path)
    return dict(artifact.get("metadata", {}))


def _validate_and_format_record(
    car_details: dict[str, Any],
    feature_columns: list[str],
    numeric_features: list[str],
    categorical_features: list[str],
) -> dict[str, Any]:
    """Validate a single car details dictionary and normalize values to match training format."""
    if not isinstance(car_details, dict):
        raise TypeError(f"Expected car_details to be a dict, got {type(car_details).__name__}.")

    missing_keys = [col for col in feature_columns if col not in car_details]
    if missing_keys:
        raise ValueError(
            f"Missing required input feature(s): {missing_keys}. "
            f"Required keys: {feature_columns}"
        )

    cleaned_record: dict[str, Any] = {}
    current_year = datetime.now().year

    for col in feature_columns:
        raw_value = car_details[col]

        if raw_value is None or (isinstance(raw_value, str) and raw_value.strip() == ""):
            raise ValueError(f"Input feature '{col}' cannot be None or empty.")

        if col in numeric_features:
            if isinstance(raw_value, bool):
                raise ValueError(f"Input feature '{col}' must be numeric, not boolean.")
            try:
                num_value = float(raw_value)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Input feature '{col}' must be a valid number, got {raw_value!r}."
                ) from exc

            if not np.isfinite(num_value):
                raise ValueError(f"Input feature '{col}' must be a finite number.")

            if col == "Year" and not (1950 <= num_value <= current_year + 1):
                raise ValueError(
                    f"'Year' must be between 1950 and {current_year + 1}, got {num_value}."
                )
            if col in {"Present_Price", "Kms_Driven", "Owner"} and num_value < 0:
                raise ValueError(f"'{col}' cannot be negative, got {num_value}.")

            cleaned_record[col] = num_value

        elif col in categorical_features:
            # Normalize whitespace and casing to match training preprocessing.
            # Unseen categories are passed through safely and handled by OneHotEncoder(handle_unknown='ignore').
            cleaned_record[col] = str(raw_value).strip().lower()

        else:
            cleaned_record[col] = raw_value

    return cleaned_record


def predict_car_price(
    car_details: dict[str, Any],
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> float:
    """Predict the selling price of a single used car from a dictionary of attributes.

    Args:
        car_details: Dictionary containing all required car attributes.
        model_path: Optional path to the saved .joblib model artifact.

    Returns:
        Predicted selling price as a non-negative Python float.
    """
    artifact = load_model_artifact(model_path)
    pipeline = artifact["pipeline"]
    feature_columns = artifact.get("feature_columns", DEFAULT_FEATURE_COLUMNS)
    numeric_features = artifact.get("numeric_features", DEFAULT_NUMERIC_FEATURES)
    categorical_features = artifact.get("categorical_features", DEFAULT_CATEGORICAL_FEATURES)

    cleaned_record = _validate_and_format_record(
        car_details,
        feature_columns=feature_columns,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
    )

    input_df = pd.DataFrame([cleaned_record], columns=feature_columns)
    prediction = float(pipeline.predict(input_df)[0])
    return round(max(0.0, prediction), 4)


def predict_batch(
    car_records: list[dict[str, Any]],
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> list[float]:
    """Predict selling prices for a list of car dictionaries in a single vectorized call."""
    if not isinstance(car_records, list) or not car_records:
        raise ValueError("car_records must be a non-empty list of car detail dictionaries.")

    artifact = load_model_artifact(model_path)
    pipeline = artifact["pipeline"]
    feature_columns = artifact.get("feature_columns", DEFAULT_FEATURE_COLUMNS)
    numeric_features = artifact.get("numeric_features", DEFAULT_NUMERIC_FEATURES)
    categorical_features = artifact.get("categorical_features", DEFAULT_CATEGORICAL_FEATURES)

    cleaned_rows = [
        _validate_and_format_record(
            rec,
            feature_columns=feature_columns,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
        )
        for rec in car_records
    ]

    input_df = pd.DataFrame(cleaned_rows, columns=feature_columns)
    preds = np.clip(pipeline.predict(input_df), 0.0, None)
    return [round(float(val), 4) for val in preds]


if __name__ == "__main__":
    sample_car = {
        "Car_Name": "swift",
        "Year": 2018,
        "Present_Price": 7.5,
        "Kms_Driven": 30000,
        "Fuel_Type": "Petrol",
        "Seller_Type": "Individual",
        "Transmission": "Manual",
        "Owner": 0,
    }

    try:
        predicted_price = predict_car_price(sample_car)
        print("Input Car Details:", sample_car)
        print(f"Predicted Selling Price: {predicted_price:.2f}")
    except Exception as error:
        print(f"Prediction failed: {error}")
