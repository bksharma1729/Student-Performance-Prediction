"""Prepare the student performance data for model training."""

from pathlib import Path

from pyspark.ml.feature import VectorAssembler
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import col, when


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "Student_Performance.csv"
TRAIN_DATA_PATH = PROJECT_ROOT / "data" / "train_data.parquet"
TEST_DATA_PATH = PROJECT_ROOT / "data" / "test_data.parquet"

TARGET_COLUMN = "Performance Index"
FEATURE_COLUMNS = [
    "Hours Studied",
    "Previous Scores",
    "Extracurricular Activities",
    "Sleep Hours",
    "Sample Question Papers Practiced",
]


def preprocess_data(spark: SparkSession) -> tuple[DataFrame, DataFrame]:
    """Clean, encode, assemble, split, and save the prepared data."""
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Student performance dataset not found: {DATA_PATH}")

    data = (
        spark.read.option("header", True)
        .option("inferSchema", True)
        .csv(str(DATA_PATH))
    )
    required_columns = set(FEATURE_COLUMNS) | {TARGET_COLUMN}
    missing_columns = sorted(required_columns - set(data.columns))
    if missing_columns:
        raise ValueError(
            "The student performance dataset is missing required columns: "
            + ", ".join(missing_columns)
        )

    cleaned_data = data.dropDuplicates()
    encoded_data = cleaned_data.withColumn(
        "Extracurricular Activities",
        when(col("Extracurricular Activities") == "Yes", 1).otherwise(0),
    )
    assembler = VectorAssembler(
        inputCols=FEATURE_COLUMNS,
        outputCol="features",
    )
    prepared_data = assembler.transform(encoded_data)
    train_data, test_data = prepared_data.randomSplit([0.8, 0.2], seed=42)

    train_data.write.mode("overwrite").parquet(str(TRAIN_DATA_PATH))
    test_data.write.mode("overwrite").parquet(str(TEST_DATA_PATH))

    print(f"Training rows: {train_data.count()}")
    print(f"Testing rows: {test_data.count()}")
    print(f"Training data saved to: {TRAIN_DATA_PATH}")
    print(f"Testing data saved to: {TEST_DATA_PATH}")
    return train_data, test_data


def main() -> None:
    spark = (
        SparkSession.builder.appName("StudentPerformancePreprocessing").getOrCreate()
    )
    try:
        preprocess_data(spark)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
