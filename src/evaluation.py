"""Evaluate saved models and compare their test-set performance."""

import csv
from pathlib import Path

from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.regression import (
    GBTRegressionModel,
    LinearRegressionModel,
    RandomForestRegressionModel,
)
from pyspark.sql import SparkSession


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_DATA_PATH = PROJECT_ROOT / "data" / "test_data.parquet"
RESULTS_PATH = PROJECT_ROOT / "results" / "model_comparison.csv"
MODEL_PATHS = {
    "Linear Regression": PROJECT_ROOT / "models" / "linear_regression",
    "Random Forest": PROJECT_ROOT / "models" / "random_forest",
    "Gradient Boosting": PROJECT_ROOT / "models" / "gradient_boosting",
}
MODEL_LOADERS = {
    "Linear Regression": LinearRegressionModel,
    "Random Forest": RandomForestRegressionModel,
    "Gradient Boosting": GBTRegressionModel,
}

LABEL_COLUMN = "Performance Index"
PREDICTION_COLUMN = "prediction"
METRICS = ("rmse", "mae", "r2")


def evaluate_models(spark: SparkSession) -> dict[str, dict[str, float]]:
    """Evaluate every saved model against the same prepared test split."""
    if not TEST_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Prepared test data not found: {TEST_DATA_PATH}. "
            "Run src/preprocessing.py first."
        )

    missing_models = [
        path for path in MODEL_PATHS.values() if not path.exists()
    ]
    if missing_models:
        paths = ", ".join(str(path) for path in missing_models)
        raise FileNotFoundError(
            f"Trained model files not found: {paths}. "
            "Run src/model_training.py first."
        )

    test_data = spark.read.parquet(str(TEST_DATA_PATH))
    evaluator = RegressionEvaluator(
        labelCol=LABEL_COLUMN,
        predictionCol=PREDICTION_COLUMN,
    )
    results: dict[str, dict[str, float]] = {}

    for model_name, model_path in MODEL_PATHS.items():
        model = MODEL_LOADERS[model_name].load(str(model_path))
        predictions = model.transform(test_data)
        results[model_name] = {
            metric: float(
                evaluator.evaluate(
                    predictions,
                    {evaluator.metricName: metric},
                )
            )
            for metric in METRICS
        }

    return results


def save_comparison(results: dict[str, dict[str, float]]) -> None:
    """Write calculated model metrics to a plain CSV file."""
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("w", newline="", encoding="utf-8") as result_file:
        writer = csv.DictWriter(result_file, fieldnames=["Model", *METRICS])
        writer.writeheader()
        for model_name, metrics in results.items():
            writer.writerow({"Model": model_name, **metrics})


def select_best_model(results: dict[str, dict[str, float]]) -> tuple[str, dict[str, float]]:
    """Return the model with the lowest calculated RMSE."""
    if not results:
        raise ValueError("No model evaluation results are available.")
    return min(results.items(), key=lambda item: item[1]["rmse"])


def main() -> None:
    spark = SparkSession.builder.appName("StudentPerformanceEvaluation").getOrCreate()
    try:
        results = evaluate_models(spark)
        save_comparison(results)
        best_model_name, best_metrics = select_best_model(results)

        print("Model comparison:")
        for model_name, metrics in results.items():
            print(
                f"{model_name}: RMSE={metrics['rmse']:.4f}, "
                f"MAE={metrics['mae']:.4f}, R²={metrics['r2']:.4f}"
            )
        print(
            f"Best model (lowest RMSE): {best_model_name} "
            f"(RMSE={best_metrics['rmse']:.4f}, "
            f"MAE={best_metrics['mae']:.4f}, R²={best_metrics['r2']:.4f})"
        )
        print(f"Comparison saved to: {RESULTS_PATH}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
