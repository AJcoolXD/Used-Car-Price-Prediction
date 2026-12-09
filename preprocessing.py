"""Data loading, cleaning, leakage-aware splitting, and preprocessing pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

TARGET_COLUMN = "Selling_Price"
NUMERIC_FEATURES = ["Year", "Present_Price", "Kms_Driven", "Owner"]
CATEGORICAL_FEATURES = ["Car_Name", "Fuel_Type", "Seller_Type", "Transmission"]
FEATURE_COLUMNS = [
    "Car_Name",
    "Year",
    "Present_Price",
    "Kms_Driven",
    "Fuel_Type",
    "Seller_Type",
    "Transmission",
    "Owner",
]
REQUIRED_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]


def load_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load the used car dataset and verify all required columns exist."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {path.resolve()}")

    df = pd.read_csv(path)
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Dataset is missing required columns: {missing_cols}. "
            f"Found columns: {list(df.columns)}"
        )

    # Retain only expected columns in deterministic order
    return df[REQUIRED_COLUMNS].copy()


def clean_and_normalize_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean target NaNs, standardize strings/types, and drop exact duplicates.

    Outliers are intentionally preserved in the dataset and handled via
    outlier-resistant scaling (RobustScaler) rather than blind row deletion.
    """
    cleaned = df.copy()
    initial_rows = len(cleaned)

    # Normalize categorical text (trim whitespace + lowercase for consistent inference)
    for col in CATEGORICAL_FEATURES:
        cleaned[col] = (
            cleaned[col]
            .astype("string")
            .str.strip()
            .str.lower()
            .replace({"": pd.NA, "nan": pd.NA, "none": pd.NA})
        )

    # Coerce numerical columns and target safely to numeric
    for col in NUMERIC_FEATURES + [TARGET_COLUMN]:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Drop rows with missing or negative target values (never impute target)
    invalid_target_mask = cleaned[TARGET_COLUMN].isna() | (cleaned[TARGET_COLUMN] < 0)
    dropped_invalid_target = int(invalid_target_mask.sum())
    cleaned = cleaned.loc[~invalid_target_mask].copy()

    # Remove exact duplicate rows to prevent direct leakage across splits
    exact_duplicates = int(cleaned.duplicated().sum())
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    # Convert string extension dtype back to object with np.nan for sklearn compatibility
    for col in CATEGORICAL_FEATURES:
        cleaned[col] = cleaned[col].astype(object).where(cleaned[col].notna(), np.nan)

    report = {
        "initial_rows": initial_rows,
        "dropped_invalid_target": dropped_invalid_target,
        "dropped_exact_duplicates": exact_duplicates,
        "remaining_rows": len(cleaned),
    }
    return cleaned, report


def detect_near_duplicate_groups(
    df: pd.DataFrame,
    group_ratio_threshold: float = 0.15,
) -> tuple[pd.Series, dict[str, Any]]:
    """Detect potential augmented/synthetic near-duplicates before train-test splitting.

    Augmented datasets often generate perturbed copies of original cars (e.g., slight
    noise in Kms_Driven or Selling_Price while sharing Car_Name, Year, Fuel_Type,
    Seller_Type, Transmission, Owner, and approximate Present_Price). Grouping on
    these quasi-identifiers ensures augmented variants stay in the same split/fold.
    """
    rounded_present_price = df["Present_Price"].round(1).astype(str)
    signature = (
        df["Car_Name"].fillna("__missing__").astype(str)
        + "|"
        + df["Year"].fillna(-1).astype(int).astype(str)
        + "|"
        + df["Fuel_Type"].fillna("__missing__").astype(str)
        + "|"
        + df["Seller_Type"].fillna("__missing__").astype(str)
        + "|"
        + df["Transmission"].fillna("__missing__").astype(str)
        + "|"
        + df["Owner"].fillna(-1).astype(int).astype(str)
        + "|"
        + rounded_present_price
    )

    group_ids = pd.Series(pd.factorize(signature)[0], index=df.index, name="near_dup_group")
    group_counts = group_ids.value_counts()
    rows_in_clusters = int(group_counts[group_counts > 1].sum())
    cluster_ratio = rows_in_clusters / max(len(df), 1)
    n_unique_groups = int(group_ids.nunique())

    # Activate grouped splitting only if near-duplicates are substantial and
    # there are enough distinct groups to support 5-fold CV and an 80/20 split.
    use_group_split = (cluster_ratio >= group_ratio_threshold) and (n_unique_groups >= 15)

    leakage_report = {
        "total_rows": len(df),
        "unique_quasi_id_groups": n_unique_groups,
        "rows_in_near_duplicate_clusters": rows_in_clusters,
        "cluster_row_ratio": round(cluster_ratio, 4),
        "use_group_split": use_group_split,
    }
    return group_ids, leakage_report


def split_dataset(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series | None, dict[str, Any]]:
    """Perform an 80:20 train-test split, using GroupShuffleSplit if near-duplicates exist."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    group_ids, leakage_report = detect_near_duplicate_groups(df)

    if leakage_report["use_group_split"]:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(splitter.split(X, y, groups=group_ids))
        X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
        y_train, y_test = y.iloc[train_idx].copy(), y.iloc[test_idx].copy()
        train_groups = group_ids.iloc[train_idx].reset_index(drop=True)
        strategy = "GroupShuffleSplit (leakage-protected for augmented near-duplicates)"
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        train_groups = None
        strategy = "Standard random 80:20 train_test_split"

    X_train = X_train.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    split_info = {
        "strategy": strategy,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "test_size": test_size,
        "random_state": random_state,
        **leakage_report,
    }
    return X_train, X_test, y_train, y_test, train_groups, split_info


def build_preprocessor(
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
    scaler_type: str = "robust",
) -> ColumnTransformer:
    """Build a leakage-free Scikit-learn preprocessing ColumnTransformer.

    - Numerical features: Median imputation + RobustScaler (default) or StandardScaler.
      RobustScaler uses median/IQR, making scaling resilient to extreme mileage or price outliers.
    - Categorical features: Most-frequent imputation + OneHotEncoder(handle_unknown='ignore').
    """
    num_cols = numeric_features or NUMERIC_FEATURES
    cat_cols = categorical_features or CATEGORICAL_FEATURES

    if scaler_type == "robust":
        scaler = RobustScaler()
    elif scaler_type == "standard":
        scaler = StandardScaler()
    else:
        raise ValueError(f"Unsupported scaler_type '{scaler_type}'. Use 'robust' or 'standard'.")

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", scaler),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, num_cols),
            ("cat", categorical_pipeline, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    return preprocessor


def extract_preprocessor_metadata(
    fitted_preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
) -> dict[str, Any]:
    """Extract learned categories, numeric ranges, and output feature names for persistence."""
    encoder: OneHotEncoder = fitted_preprocessor.named_transformers_["cat"].named_steps["encoder"]
    valid_categories = {
        col: [str(val) for val in cats]
        for col, cats in zip(CATEGORICAL_FEATURES, encoder.categories_)
    }

    numeric_ranges = {}
    for col in NUMERIC_FEATURES:
        series = pd.to_numeric(X_train[col], errors="coerce").dropna()
        numeric_ranges[col] = {
            "min": float(series.min()) if not series.empty else None,
            "max": float(series.max()) if not series.empty else None,
            "median": float(series.median()) if not series.empty else None,
        }

    transformed_feature_names = [
        str(name) for name in fitted_preprocessor.get_feature_names_out()
    ]

    return {
        "valid_categories": valid_categories,
        "numeric_ranges": numeric_ranges,
        "transformed_feature_names": transformed_feature_names,
        "num_transformed_features": len(transformed_feature_names),
    }
