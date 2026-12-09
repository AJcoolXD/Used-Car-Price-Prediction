"""Main entry point for EDA, model training, tuning, evaluation, and serialization."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import sklearn

from evaluation import (
    compute_regression_metrics,
    plot_best_model_diagnostics,
    plot_model_comparison,
    run_eda,
)
from model_training import (
    HAS_LIGHTGBM,
    HAS_XGBOOST,
    RANDOM_STATE,
    evaluate_baseline_models,
    select_final_model,
    tune_promising_models,
)
from preprocessing import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    clean_and_normalize_data,
    extract_preprocessor_metadata,
    load_dataset,
    split_dataset,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Used Car Price Prediction - Complete ML Training Pipeline"
    )
    parser.add_argument(
        "--data",
        type=str,
        default="car_data_augmented.csv",
        help="Path to the input CSV dataset (default: car_data_augmented.csv)",
    )
    parser.add_argument(
        "--model-out",
        type=str,
        default="models/used_car_model.joblib",
        help="Destination path for the saved pipeline artifact",
    )
    parser.add_argument(
        "--viz-dir",
        type=str,
        default="visualizations",
        help="Directory to save EDA and evaluation charts",
    )
    parser.add_argument(
        "--eda-only",
        action="store_true",
        help="Run Exploratory Data Analysis only and exit without training",
    )
    parser.add_argument(
        "--skip-eda",
        action="store_true",
        help="Skip EDA chart generation and jump straight to training",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Number of K-Fold cross-validation splits (default: 5)",
    )
    parser.add_argument(
        "--tune-top-k",
        type=int,
        default=4,
        help="Number of top baseline models to tune (default: 4)",
    )
    parser.add_argument(
        "--n-iter",
        type=int,
        default=25,
        help="RandomizedSearchCV iterations per tuned model (default: 25)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = base_dir / data_path

    model_out_path = Path(args.model_out)
    if not model_out_path.is_absolute():
        model_out_path = base_dir / model_out_path

    viz_dir = Path(args.viz_dir)
    if not viz_dir.is_absolute():
        viz_dir = base_dir / viz_dir

    # 1. Load raw dataset
    print(f"Loading dataset from: {data_path}")
    raw_df = load_dataset(data_path)

    # 2. Exploratory Data Analysis
    if not args.skip_eda:
        run_eda(raw_df, output_dir=viz_dir)
        if args.eda_only:
            print("\n--eda-only flag specified. Exiting after EDA.")
            return

    # 3. Clean data & investigate leakage before splitting
    cleaned_df, clean_report = clean_and_normalize_data(raw_df)
    print("\n" + "=" * 72)
    print("DATA CLEANING & LEAKAGE-AWARE SPLITTING")
    print("=" * 72)
    print(f"Initial rows             : {clean_report['initial_rows']}")
    print(f"Dropped invalid targets  : {clean_report['dropped_invalid_target']}")
    print(f"Dropped exact duplicates : {clean_report['dropped_exact_duplicates']}")
    print(f"Remaining clean rows     : {clean_report['remaining_rows']}")

    X_train, X_test, y_train, y_test, train_groups, split_info = split_dataset(
        cleaned_df, test_size=0.20, random_state=RANDOM_STATE
    )
    print(f"Near-duplicate cluster % : {split_info['cluster_row_ratio'] * 100:.2f}%")
    print(f"Splitting strategy       : {split_info['strategy']}")
    print(f"Train rows / Test rows   : {split_info['train_rows']} / {split_info['test_rows']}")

    # 4. Baseline model comparison (CV on training data only)
    print("\n" + "=" * 72)
    print(f"BASELINE MODEL COMPARISON ({args.cv_folds}-Fold CV on Training Set Only)")
    print(
        f"Optional Libraries -> XGBoost: {'Enabled' if HAS_XGBOOST else 'Not installed'} | "
        f"LightGBM: {'Enabled' if HAS_LIGHTGBM else 'Not installed'}"
    )
    print("=" * 72)

    baseline_df, baseline_pipelines = evaluate_baseline_models(
        X_train,
        y_train,
        train_groups=train_groups,
        n_splits=args.cv_folds,
        random_state=RANDOM_STATE,
    )
    display_cols = ["Model", "CV_RMSE", "CV_MAE", "CV_MSE", "CV_R2", "Train_R2", "Overfit_Gap_R2"]
    print(baseline_df[display_cols].round(4).to_string(index=False))
    plot_model_comparison(baseline_df, metric_col="CV_RMSE", output_dir=viz_dir)

    # 5. Hyperparameter optimization on promising models
    print("\n" + "=" * 72)
    print("HYPERPARAMETER OPTIMIZATION (Untuned vs Tuned CV Comparison)")
    print("=" * 72)
    tuned_df, tuned_artifacts = tune_promising_models(
        X_train,
        y_train,
        baseline_df=baseline_df,
        baseline_pipelines=baseline_pipelines,
        train_groups=train_groups,
        top_k=args.tune_top_k,
        n_splits=args.cv_folds,
        n_iter=args.n_iter,
        random_state=RANDOM_STATE,
    )
    print(tuned_df.round(4).to_string(index=False))

    # 6. Select winning model strictly via CV RMSE & refit on full training data
    winner_name, best_pipeline, winner_info = select_final_model(
        baseline_df=baseline_df,
        baseline_pipelines=baseline_pipelines,
        tuned_artifacts=tuned_artifacts,
        X_train=X_train,
        y_train=y_train,
    )

    # 7. Single final evaluation on the untouched 20% holdout test set
    y_test_pred = np.clip(best_pipeline.predict(X_test), 0.0, None)
    test_metrics = compute_regression_metrics(y_test, y_test_pred)

    print("\n" + "=" * 72)
    print("FINAL SELECTED MODEL & HOLDOUT TEST EVALUATION")
    print("=" * 72)
    print(f"Selected Model  : {winner_name}")
    if winner_info["best_params"]:
        print(f"Best Parameters : {json.dumps(winner_info['best_params'], indent=2)}")
    print("\nCross-Validation Performance (Selection Criterion):")
    for k, v in winner_info["cv_metrics"].items():
        print(f"  {k:<16}: {v:.4f}")
    print("\nUntouched Holdout Test Set Performance:")
    for k, v in test_metrics.items():
        print(f"  Test {k:<11}: {v:.4f}")
    print(
        f"\nBusiness Interpretation: On unseen cars, predictions deviate by an average of "
        f"{test_metrics['MAE']:.2f} price units (MAE), with RMSE={test_metrics['RMSE']:.2f} "
        f"and R²={test_metrics['R2']:.4f}."
    )

    diag_paths = plot_best_model_diagnostics(
        pipeline=best_pipeline,
        X_test=X_test,
        y_test=y_test,
        y_pred=y_test_pred,
        model_name=winner_name,
        output_dir=viz_dir,
        random_state=RANDOM_STATE,
    )
    print("\nDiagnostic plots generated:")
    for path in diag_paths:
        print(f"  - {path}")

    # 8. Save complete fitted pipeline + metadata via joblib
    model_out_path.parent.mkdir(parents=True, exist_ok=True)
    preprocessor_meta = extract_preprocessor_metadata(
        best_pipeline.named_steps["preprocessor"], X_train
    )

    metadata = {
        "model_name": winner_name,
        "best_params": winner_info["best_params"],
        "cv_metrics": {k: round(float(v), 6) for k, v in winner_info["cv_metrics"].items()},
        "test_metrics": {k: round(float(v), 6) for k, v in test_metrics.items()},
        "feature_columns": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "target_column": TARGET_COLUMN,
        "split_info": split_info,
        "cleaning_report": clean_report,
        "valid_categories": preprocessor_meta["valid_categories"],
        "numeric_ranges": preprocessor_meta["numeric_ranges"],
        "num_transformed_features": preprocessor_meta["num_transformed_features"],
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "sklearn_version": sklearn.__version__,
        "random_state": RANDOM_STATE,
    }

    artifact = {
        "pipeline": best_pipeline,
        "feature_columns": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "target_column": TARGET_COLUMN,
        "metadata": metadata,
    }

    joblib.dump(artifact, model_out_path)
    metadata_path = model_out_path.parent / "model_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\n" + "=" * 72)
    print("MODEL PERSISTENCE VERIFICATION")
    print("=" * 72)
    print(f"Saved complete pipeline : {model_out_path}")
    print(f"Saved metadata JSON     : {metadata_path}")

    # Smoke-test reload independence
    reloaded = joblib.load(model_out_path)
    sample_pred = float(np.clip(reloaded["pipeline"].predict(X_test.iloc[[0]])[0], 0.0, None))
    print(
        f"Reload smoke test passed -> Sample actual: {y_test.iloc[0]:.2f} | "
        f"Reloaded prediction: {sample_pred:.2f}"
    )


if __name__ == "__main__":
    main()
