"""Train and save the project's three predictive models."""

from pathlib import Path

from pyspark.ml.regression import (
    GBTRegressor,
    GBTRegressionModel,
    LinearRegression,
    LinearRegressionModel,
    RandomForestRegressor,
    RandomForestRegressionModel,
)
from pyspark.sql import DataFrame, SparkSession


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_DATA_PATH = PROJECT_ROOT / "data" / "train_data.parquet"
TEST_DATA_PATH = PROJECT_ROOT / "data" / "test_data.parquet"
MODEL_PATHS = {
    "Linear Regression": PROJECT_ROOT / "models" / "linear_regression",
    "Random Forest": PROJECT_ROOT / "models" / "random_forest",
    "Gradient Boosting": PROJECT_ROOT / "models" / "gradient_boosting",
}

FEATURE_COLUMN = "features"
LABEL_COLUMN = "Performance Index"


def load_prepared_data(spark: SparkSession) -> tuple[DataFrame, DataFrame]:
    """Load the train and test splits created by preprocessing.py."""
    missing_paths = [
        path for path in (TRAIN_DATA_PATH, TEST_DATA_PATH) if not path.exists()
    ]
    if missing_paths:
        paths = ", ".join(str(path) for path in missing_paths)
        raise FileNotFoundError(
            f"Prepared Parquet data not found: {paths}. "
            "Run src/preprocessing.py first."
        )

    return (
        spark.read.parquet(str(TRAIN_DATA_PATH)),
        spark.read.parquet(str(TEST_DATA_PATH)),
    )


def _fit_and_save(estimator, train_data: DataFrame, model_path: Path):
    model = estimator.fit(train_data)
    model.write().overwrite().save(str(model_path))
    print(f"Model saved to: {model_path}")
    return model


def train_linear_regression(train_data: DataFrame):
    """Fit the notebook-configured Linear Regression model."""
    estimator = LinearRegression(
        featuresCol=FEATURE_COLUMN,
        labelCol=LABEL_COLUMN,
    )
    return _fit_and_save(estimator, train_data, MODEL_PATHS["Linear Regression"])


def train_random_forest(train_data: DataFrame):
    """Fit the notebook-configured Random Forest model."""
    estimator = RandomForestRegressor(
        featuresCol=FEATURE_COLUMN,
        labelCol=LABEL_COLUMN,
        numTrees=20,
        maxDepth=5,
        seed=42,
    )
    return _fit_and_save(estimator, train_data, MODEL_PATHS["Random Forest"])


def train_gradient_boosting(train_data: DataFrame):
    """Fit the notebook-configured Gradient Boosting model."""
    estimator = GBTRegressor(
        featuresCol=FEATURE_COLUMN,
        labelCol=LABEL_COLUMN,
        maxIter=20,
        maxDepth=5,
        seed=42,
    )
    return _fit_and_save(estimator, train_data, MODEL_PATHS["Gradient Boosting"])


def train_all_models(spark: SparkSession) -> dict[str, object]:
    """Load the prepared training split and train all three models."""
    train_data, _ = load_prepared_data(spark)
    return {
        "Linear Regression": train_linear_regression(train_data),
        "Random Forest": train_random_forest(train_data),
        "Gradient Boosting": train_gradient_boosting(train_data),
    }


def main() -> None:
    spark = SparkSession.builder.appName("StudentPerformanceModelTraining").getOrCreate()
    try:
        train_all_models(spark)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
