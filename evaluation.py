"""Exploratory Data Analysis (EDA), evaluation metrics, and diagnostic visualizations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

# Non-interactive backend prevents blocking script execution in terminal/headless environments
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET_COLUMN

sns.set_theme(style="whitegrid", context="notebook")


def run_eda(df: pd.DataFrame, output_dir: str | Path = "visualizations") -> dict[str, Any]:
    """Perform thorough EDA, print observations, and save visualizations."""
    viz_dir = Path(output_dir)
    viz_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 72)
    print("EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 72)
    print(f"Dataset shape: {df.shape[0]} rows x {df.shape[1]} columns\n")

    print("Column Data Types:")
    print(df.dtypes.to_string())

    missing_counts = df.isna().sum()
    missing_pct = (missing_counts / len(df) * 100).round(2)
    missing_df = pd.DataFrame({"Missing_Count": missing_counts, "Missing_%": missing_pct})
    print("\nMissing Value Summary:")
    print(missing_df.to_string())

    dup_count = int(df.duplicated().sum())
    print(f"\nExact Duplicate Records: {dup_count} ({dup_count / max(len(df), 1) * 100:.2f}%)")

    num_cols_with_target = NUMERIC_FEATURES + [TARGET_COLUMN]
    print("\nStatistical Summary (Numerical Columns):")
    print(df[num_cols_with_target].describe().T.round(3).to_string())

    # IQR Outlier Detection Report
    outlier_summary = {}
    print("\nIQR Outlier Inspection (1.5 * IQR rule):")
    for col in num_cols_with_target:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_outliers = int(((series < lower) | (series > upper)).sum())
        outlier_summary[col] = {
            "count": n_outliers,
            "pct": round(n_outliers / max(len(series), 1) * 100, 2),
            "lower_bound": round(float(lower), 3),
            "upper_bound": round(float(upper), 3),
        }
        print(
            f"  - {col:<15}: {n_outliers:>4} outliers "
            f"({outlier_summary[col]['pct']:>5.2f}%) | bounds=[{lower:.2f}, {upper:.2f}]"
        )

    # Categorical Summary
    print("\nCategorical Feature Distributions:")
    for col in CATEGORICAL_FEATURES:
        n_unique = df[col].nunique(dropna=True)
        top_vals = df[col].value_counts(dropna=False).head(5).to_dict()
        print(f"  - {col:<15}: {n_unique} unique values | Top 5: {top_vals}")

    # Key Correlations with Target
    corr_matrix = df[num_cols_with_target].corr(numeric_only=True)
    target_corr = corr_matrix[TARGET_COLUMN].drop(TARGET_COLUMN).sort_values(ascending=False)
    print("\nKey Observations:")
    print(
        f"  1. Target '{TARGET_COLUMN}' skewness: {df[TARGET_COLUMN].skew():.2f} "
        f"(median={df[TARGET_COLUMN].median():.2f}, mean={df[TARGET_COLUMN].mean():.2f})."
    )
    strongest_feat = target_corr.abs().idxmax()
    print(
        f"  2. Strongest linear predictor of '{TARGET_COLUMN}': "
        f"'{strongest_feat}' (r = {target_corr[strongest_feat]:.3f})."
    )
    if dup_count > 0:
        print(
            f"  3. Found {dup_count} exact duplicates; these will be removed before splitting "
            "to prevent optimistic evaluation leakage."
        )
    high_card_cats = [c for c in CATEGORICAL_FEATURES if df[c].nunique() > 20]
    if high_card_cats:
        print(
            f"  4. High-cardinality categorical columns detected: {high_card_cats}. "
            "OneHotEncoder(handle_unknown='ignore') + regularization will prevent unseen-label failures."
        )

    # 1. Target distribution plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(df[TARGET_COLUMN].dropna(), kde=True, bins=30, ax=axes[0], color="#2b6cb0")
    axes[0].set_title(f"Distribution of {TARGET_COLUMN}")
    axes[0].set_xlabel(TARGET_COLUMN)
    sns.boxplot(x=df[TARGET_COLUMN].dropna(), ax=axes[1], color="#63b3ed")
    axes[1].set_title(f"Boxplot of {TARGET_COLUMN}")
    fig.tight_layout()
    fig.savefig(viz_dir / "01_target_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Correlation heatmap
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Numerical Feature Correlation Heatmap")
    fig.tight_layout()
    fig.savefig(viz_dir / "02_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # 3. Numerical feature distributions
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, col in zip(axes.ravel(), NUMERIC_FEATURES):
        sns.histplot(df[col].dropna(), kde=True, bins=25, ax=ax, color="#319795")
        ax.set_title(f"Distribution of {col}")
    fig.tight_layout()
    fig.savefig(viz_dir / "03_numerical_distributions.png", dpi=150)
    plt.close(fig)

    # 4. Outlier boxplots
    fig, axes = plt.subplots(1, len(num_cols_with_target), figsize=(16, 4.5))
    for ax, col in zip(axes, num_cols_with_target):
        sns.boxplot(y=df[col].dropna(), ax=ax, color="#ed8936")
        ax.set_title(col)
    fig.suptitle("Outlier Detection Boxplots", y=1.02)
    fig.tight_layout()
    fig.savefig(viz_dir / "04_outlier_boxplots.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 5. Relationship between individual features and Selling_Price
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    for ax, col in zip(axes[0], NUMERIC_FEATURES):
        sns.scatterplot(data=df, x=col, y=TARGET_COLUMN, alpha=0.65, ax=ax, color="#2b6cb0")
        ax.set_title(f"{col} vs {TARGET_COLUMN}")

    low_card_cats = [c for c in CATEGORICAL_FEATURES if c != "Car_Name"]
    for ax, col in zip(axes[1, : len(low_card_cats)], low_card_cats):
        sns.boxplot(data=df, x=col, y=TARGET_COLUMN, ax=ax, color="#81e6d9")
        ax.set_title(f"{col} vs {TARGET_COLUMN}")
        ax.tick_params(axis="x", rotation=20)

    # Top 10 Car_Names by frequency vs Selling_Price
    top_cars = df["Car_Name"].value_counts().head(10).index
    sns.boxplot(
        data=df[df["Car_Name"].isin(top_cars)],
        y="Car_Name",
        x=TARGET_COLUMN,
        ax=axes[1, 3],
        color="#90cdf4",
    )
    axes[1, 3].set_title(f"Top 10 Car_Name vs {TARGET_COLUMN}")
    fig.tight_layout()
    fig.savefig(viz_dir / "05_features_vs_selling_price.png", dpi=150)
    plt.close(fig)

    # 6. Categorical feature distributions
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, col in zip(axes.ravel(), low_card_cats):
        order = df[col].value_counts().index
        sns.countplot(data=df, x=col, order=order, ax=ax, color="#4c51bf")
        ax.set_title(f"Distribution of {col}")
        ax.tick_params(axis="x", rotation=15)

    top_15_cars = df["Car_Name"].value_counts().head(15)
    sns.barplot(x=top_15_cars.values, y=top_15_cars.index, ax=axes[1, 1], color="#4c51bf")
    axes[1, 1].set_title("Top 15 Most Frequent Car_Name Values")
    axes[1, 1].set_xlabel("Count")
    fig.tight_layout()
    fig.savefig(viz_dir / "06_categorical_distributions.png", dpi=150)
    plt.close(fig)

    print(f"\nEDA visualizations saved to: {viz_dir.resolve()}")
    return {
        "shape": df.shape,
        "exact_duplicates": dup_count,
        "missing_counts": missing_counts.to_dict(),
        "outliers": outlier_summary,
        "target_correlations": target_corr.round(4).to_dict(),
    }


def compute_regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Compute standard regression metrics: MAE, MSE, RMSE, and R2."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    metric_col: str = "CV_RMSE",
    output_dir: str | Path = "visualizations",
    filename: str = "07_model_comparison.png",
) -> Path:
    """Save a horizontal bar chart comparing models by cross-validation RMSE."""
    viz_dir = Path(output_dir)
    viz_dir.mkdir(parents=True, exist_ok=True)
    sorted_df = comparison_df.sort_values(metric_col, ascending=True)

    fig, ax = plt.subplots(figsize=(10, max(4.5, 0.5 * len(sorted_df))))
    sns.barplot(data=sorted_df, x=metric_col, y="Model", ax=ax, color="#2b6cb0")
    ax.set_title(f"Model Comparison ({metric_col} - Lower is Better)")
    ax.set_xlabel(metric_col)
    ax.set_ylabel("Model")

    for idx, val in enumerate(sorted_df[metric_col]):
        ax.text(val, idx, f" {val:.3f}", va="center", fontsize=9)

    fig.tight_layout()
    out_path = viz_dir / filename
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _extract_feature_importances(
    pipeline: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    random_state: int = 42,
) -> tuple[pd.Series, str]:
    """Extract feature importance from tree models, linear coefficients, or permutation importance."""
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    transformed_names = [
        name.replace("num__", "").replace("cat__", "")
        for name in preprocessor.get_feature_names_out()
    ]

    if hasattr(model, "feature_importances_"):
        importances = pd.Series(model.feature_importances_, index=transformed_names)
        return importances.sort_values(ascending=False), "Impurity / Split Feature Importance"

    if hasattr(model, "coef_"):
        coefs = np.abs(np.ravel(model.coef_))
        importances = pd.Series(coefs, index=transformed_names)
        return importances.sort_values(ascending=False), "Absolute Standardized Coefficient"

    # Fallback for models without native importance (e.g., HistGradientBoostingRegressor)
    perm = permutation_importance(
        pipeline,
        X_test,
        y_test,
        n_repeats=15,
        random_state=random_state,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    importances = pd.Series(perm.importances_mean, index=X_test.columns)
    return importances.sort_values(ascending=False), "Permutation Importance (RMSE Impact)"


def plot_best_model_diagnostics(
    pipeline: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_pred: np.ndarray,
    model_name: str,
    output_dir: str | Path = "visualizations",
    random_state: int = 42,
) -> list[Path]:
    """Generate the 4 required diagnostic plots for the selected best model."""
    viz_dir = Path(output_dir)
    viz_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    residuals = np.asarray(y_test) - np.asarray(y_pred)

    # 1. Actual vs Predicted Price plot
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.scatterplot(x=y_test, y=y_pred, alpha=0.75, ax=ax, color="#2b6cb0")
    min_val = min(float(np.min(y_test)), float(np.min(y_pred)))
    max_val = max(float(np.max(y_test)), float(np.max(y_pred)))
    ax.plot([min_val, max_val], [min_val, max_val], "r--", lw=1.8, label="Perfect Prediction")
    ax.set_title(f"Actual vs Predicted Selling Price ({model_name})")
    ax.set_xlabel("Actual Selling Price")
    ax.set_ylabel("Predicted Selling Price")
    ax.legend()
    fig.tight_layout()
    p1 = viz_dir / "08_actual_vs_predicted.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Residual distribution plot
    fig, ax = plt.subplots(figsize=(7.5, 5))
    sns.histplot(residuals, kde=True, bins=25, ax=ax, color="#319795")
    ax.axvline(0.0, color="red", linestyle="--", lw=1.5, label="Zero Residual")
    ax.set_title(f"Residual Distribution ({model_name})")
    ax.set_xlabel("Residual (Actual - Predicted)")
    ax.legend()
    fig.tight_layout()
    p2 = viz_dir / "09_residual_distribution.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Residuals vs Predicted Price plot
    fig, ax = plt.subplots(figsize=(7.5, 5))
    sns.scatterplot(x=y_pred, y=residuals, alpha=0.75, ax=ax, color="#805ad5")
    ax.axhline(0.0, color="red", linestyle="--", lw=1.5)
    ax.set_title(f"Residuals vs Predicted Selling Price ({model_name})")
    ax.set_xlabel("Predicted Selling Price")
    ax.set_ylabel("Residual (Actual - Predicted)")
    fig.tight_layout()
    p3 = viz_dir / "10_residuals_vs_predicted.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved_paths.append(p3)

    # 4. Feature importance plot (top 20 features)
    importances, method_label = _extract_feature_importances(
        pipeline, X_test, y_test, random_state=random_state
    )
    top_n = importances.head(20)
    fig, ax = plt.subplots(figsize=(9, max(5, 0.35 * len(top_n))))
    sns.barplot(x=top_n.values, y=top_n.index, ax=ax, color="#dd6b20")
    ax.set_title(f"Top {len(top_n)} Features — {model_name}\n({method_label})")
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    p4 = viz_dir / "11_feature_importance.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved_paths.append(p4)

    return saved_paths
