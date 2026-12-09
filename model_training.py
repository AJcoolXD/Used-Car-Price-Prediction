"""Model benchmarking, cross-validation, hyperparameter tuning, and model selection."""

from __future__ import annotations

from itertools import product
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    KFold,
    RandomizedSearchCV,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from preprocessing import build_preprocessor

# Optional dependencies: enabled automatically if installed
try:
    from xgboost import XGBRegressor

    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    from lightgbm import LGBMRegressor

    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

RANDOM_STATE = 42


def get_candidate_models(random_state: int = RANDOM_STATE) -> dict[str, Any]:
    """Return all 8 required Scikit-learn regressors plus optional XGBoost/LightGBM."""
    models: dict[str, Any] = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Lasso Regression": Lasso(alpha=0.05, max_iter=10000, random_state=random_state),
        "Decision Tree": DecisionTreeRegressor(random_state=random_state),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, random_state=random_state, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, random_state=random_state
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=200, random_state=random_state, n_jobs=-1
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(random_state=random_state),
    }

    if HAS_XGBOOST:
        models["XGBoost"] = XGBRegressor(
            n_estimators=200,
            learning_rate=0.08,
            max_depth=5,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="reg:squarederror",
            verbosity=0,
            random_state=random_state,
            n_jobs=-1,
        )

    if HAS_LIGHTGBM:
        models["LightGBM"] = LGBMRegressor(
            n_estimators=200,
            learning_rate=0.08,
            num_leaves=31,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=random_state,
            verbose=-1,
            n_jobs=-1,
        )

    return models


def get_cv_splitter(
    train_groups: pd.Series | None,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> tuple[Any, pd.Series | None]:
    """Return GroupKFold if augmented near-duplicate clusters exist, else shuffled KFold."""
    if train_groups is not None:
        unique_groups = int(train_groups.nunique())
        effective_splits = min(n_splits, unique_groups)
        return GroupKFold(n_splits=effective_splits), train_groups
    return KFold(n_splits=n_splits, shuffle=True, random_state=random_state), None


def build_model_pipeline(estimator: Any, scaler_type: str = "robust") -> Pipeline:
    """Wrap the preprocessing ColumnTransformer and regressor into one unified Pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(scaler_type=scaler_type)),
            ("model", estimator),
        ]
    )


def _evaluate_pipeline_cv(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: Any,
    groups: pd.Series | None = None,
) -> dict[str, float]:
    """Run cross-validation on training data only and compute MAE, MSE, RMSE, and R2."""
    scoring = {
        "mae": "neg_mean_absolute_error",
        "mse": "neg_mean_squared_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }
    cv_out = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        groups=groups,
        scoring=scoring,
        return_train_score=True,
        n_jobs=-1,
    )

    cv_mae = float(-np.mean(cv_out["test_mae"]))
    cv_mse = float(-np.mean(cv_out["test_mse"]))
    cv_rmse = float(-np.mean(cv_out["test_rmse"]))
    cv_rmse_std = float(np.std(-cv_out["test_rmse"]))
    cv_r2 = float(np.mean(cv_out["test_r2"]))
    train_r2 = float(np.mean(cv_out["train_r2"]))

    return {
        "CV_MAE": cv_mae,
        "CV_MSE": cv_mse,
        "CV_RMSE": cv_rmse,
        "CV_RMSE_Std": cv_rmse_std,
        "CV_R2": cv_r2,
        "Train_R2": train_r2,
        "Overfit_Gap_R2": train_r2 - cv_r2,
    }


def evaluate_baseline_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    train_groups: pd.Series | None = None,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    """Benchmark all baseline models using training-set cross-validation."""
    models = get_candidate_models(random_state=random_state)
    cv, groups = get_cv_splitter(train_groups, n_splits=n_splits, random_state=random_state)

    records: list[dict[str, Any]] = []
    pipelines: dict[str, Pipeline] = {}

    for name, estimator in models.items():
        pipe = build_model_pipeline(estimator, scaler_type="robust")
        metrics = _evaluate_pipeline_cv(pipe, X_train, y_train, cv=cv, groups=groups)
        records.append({"Model": name, **metrics})
        pipelines[name] = pipe

    comparison_df = (
        pd.DataFrame(records)
        .sort_values(by="CV_RMSE", ascending=True)
        .reset_index(drop=True)
    )
    return comparison_df, pipelines


def get_hyperparameter_spaces() -> dict[str, dict[str, Any]]:
    """Define compact, overfitting-conscious search spaces tailored to small/medium datasets."""
    return {
        "Ridge Regression": {
            "search_type": "grid",
            "params": {
                "model__alpha": [0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0],
            },
        },
        "Lasso Regression": {
            "search_type": "grid",
            "params": {
                "model__alpha": [0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0],
            },
        },
        "Random Forest": {
            "search_type": "random",
            "params": {
                "model__n_estimators": [150, 250, 400, 600],
                "model__max_depth": [None, 6, 10, 14, 20],
                "model__min_samples_split": [2, 4, 6, 10],
                "model__min_samples_leaf": [1, 2, 3, 5],
                "model__max_features": ["sqrt", "log2", 0.7, 1.0],
            },
        },
        "Extra Trees": {
            "search_type": "random",
            "params": {
                "model__n_estimators": [150, 250, 400, 600],
                "model__max_depth": [None, 8, 12, 18],
                "model__min_samples_split": [2, 4, 6, 10],
                "model__min_samples_leaf": [1, 2, 3, 5],
                "model__max_features": ["sqrt", 0.7, 1.0],
            },
        },
        "Gradient Boosting": {
            "search_type": "random",
            "params": {
                "model__n_estimators": [100, 200, 300, 450],
                "model__learning_rate": [0.02, 0.05, 0.08, 0.12],
                "model__max_depth": [2, 3, 4, 5],
                "model__subsample": [0.7, 0.85, 1.0],
                "model__min_samples_leaf": [1, 2, 4],
            },
        },
        "HistGradientBoosting": {
            "search_type": "random",
            "params": {
                "model__max_iter": [100, 200, 350, 500],
                "model__learning_rate": [0.02, 0.05, 0.08, 0.12],
                "model__max_depth": [3, 5, 7, None],
                "model__min_samples_leaf": [5, 10, 20, 30],
                "model__l2_regularization": [0.0, 0.1, 1.0, 5.0],
            },
        },
        "XGBoost": {
            "search_type": "random",
            "params": {
                "model__n_estimators": [150, 250, 400],
                "model__learning_rate": [0.02, 0.05, 0.08, 0.12],
                "model__max_depth": [3, 4, 5, 6],
                "model__subsample": [0.7, 0.85, 1.0],
                "model__colsample_bytree": [0.7, 0.85, 1.0],
                "model__reg_lambda": [0.5, 1.0, 3.0, 10.0],
            },
        },
        "LightGBM": {
            "search_type": "random",
            "params": {
                "model__n_estimators": [150, 250, 400],
                "model__learning_rate": [0.02, 0.05, 0.08, 0.12],
                "model__num_leaves": [15, 31, 50],
                "model__min_child_samples": [5, 10, 20, 30],
                "model__subsample": [0.7, 0.85, 1.0],
                "model__reg_lambda": [0.0, 1.0, 5.0],
            },
        },
    }


def _count_grid_combinations(param_grid: dict[str, list[Any]]) -> int:
    return sum(1 for _ in product(*param_grid.values()))


def tune_promising_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    baseline_df: pd.DataFrame,
    baseline_pipelines: dict[str, Pipeline],
    train_groups: pd.Series | None = None,
    top_k: int = 4,
    n_splits: int = 5,
    n_iter: int = 25,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Tune top promising models (always including Random Forest & Gradient Boosting) via CV."""
    spaces = get_hyperparameter_spaces()
    cv, groups = get_cv_splitter(train_groups, n_splits=n_splits, random_state=random_state)

    # Choose top_k tunable models by baseline CV_RMSE, ensuring RF & GB are covered
    tunable_ranked = [m for m in baseline_df["Model"] if m in spaces]
    selected_to_tune = tunable_ranked[:top_k]
    for must_check in ("Random Forest", "Gradient Boosting"):
        if must_check in tunable_ranked and must_check not in selected_to_tune:
            selected_to_tune.append(must_check)

    comparison_rows: list[dict[str, Any]] = []
    tuned_artifacts: dict[str, dict[str, Any]] = {}

    for name in selected_to_tune:
        spec = spaces[name]
        param_space = spec["params"]
        base_pipe = baseline_pipelines[name]

        if spec["search_type"] == "grid":
            search = GridSearchCV(
                estimator=base_pipe,
                param_grid=param_space,
                scoring="neg_root_mean_squared_error",
                cv=cv,
                n_jobs=-1,
                refit=True,
            )
        else:
            max_combos = _count_grid_combinations(param_space)
            search = RandomizedSearchCV(
                estimator=base_pipe,
                param_distributions=param_space,
                n_iter=min(n_iter, max_combos),
                scoring="neg_root_mean_squared_error",
                cv=cv,
                random_state=random_state,
                n_jobs=-1,
                refit=True,
            )

        search.fit(X_train, y_train, groups=groups)
        best_pipe: Pipeline = search.best_estimator_

        # Re-evaluate tuned pipeline with identical CV scoring for apples-to-apples comparison
        tuned_metrics = _evaluate_pipeline_cv(best_pipe, X_train, y_train, cv=cv, groups=groups)
        base_row = baseline_df.loc[baseline_df["Model"] == name].iloc[0]

        comparison_rows.append(
            {
                "Model": name,
                "Untuned_CV_RMSE": float(base_row["CV_RMSE"]),
                "Tuned_CV_RMSE": tuned_metrics["CV_RMSE"],
                "RMSE_Improvement": float(base_row["CV_RMSE"]) - tuned_metrics["CV_RMSE"],
                "Untuned_CV_R2": float(base_row["CV_R2"]),
                "Tuned_CV_R2": tuned_metrics["CV_R2"],
                "Tuned_CV_MAE": tuned_metrics["CV_MAE"],
                "Tuned_CV_MSE": tuned_metrics["CV_MSE"],
                "Tuned_Overfit_Gap_R2": tuned_metrics["Overfit_Gap_R2"],
            }
        )

        tuned_artifacts[name] = {
            "pipeline": best_pipe,
            "best_params": {
                k: (v.item() if hasattr(v, "item") else v)
                for k, v in search.best_params_.items()
            },
            "cv_metrics": tuned_metrics,
        }

    tuned_df = (
        pd.DataFrame(comparison_rows)
        .sort_values(by="Tuned_CV_RMSE", ascending=True)
        .reset_index(drop=True)
    )
    return tuned_df, tuned_artifacts


def select_final_model(
    baseline_df: pd.DataFrame,
    baseline_pipelines: dict[str, Pipeline],
    tuned_artifacts: dict[str, dict[str, Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> tuple[str, Pipeline, dict[str, Any]]:
    """Select the single best model across untuned and tuned candidates by CV_RMSE.

    Refits the winning pipeline on the full training dataset before returning.
    """
    candidates: list[dict[str, Any]] = []

    for _, row in baseline_df.iterrows():
        name = str(row["Model"])
        candidates.append(
            {
                "label": f"{name} (Baseline)",
                "base_name": name,
                "is_tuned": False,
                "cv_rmse": float(row["CV_RMSE"]),
                "cv_metrics": {
                    "CV_MAE": float(row["CV_MAE"]),
                    "CV_MSE": float(row["CV_MSE"]),
                    "CV_RMSE": float(row["CV_RMSE"]),
                    "CV_R2": float(row["CV_R2"]),
                    "Train_R2": float(row["Train_R2"]),
                    "Overfit_Gap_R2": float(row["Overfit_Gap_R2"]),
                },
                "best_params": {},
                "pipeline": baseline_pipelines[name],
            }
        )

    for name, info in tuned_artifacts.items():
        candidates.append(
            {
                "label": f"{name} (Tuned)",
                "base_name": name,
                "is_tuned": True,
                "cv_rmse": float(info["cv_metrics"]["CV_RMSE"]),
                "cv_metrics": info["cv_metrics"],
                "best_params": info["best_params"],
                "pipeline": info["pipeline"],
            }
        )

    winner = min(candidates, key=lambda item: item["cv_rmse"])
    winning_pipeline: Pipeline = winner["pipeline"]
    winning_pipeline.fit(X_train, y_train)

    return winner["label"], winning_pipeline, winner
