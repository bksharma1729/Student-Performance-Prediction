# Student-Performance-Prediction
 A PySpark-based Student Performance Prediction project using Linear Regression, Random Forest, and Gradient Boosting. Features an interactive Streamlit dashboard with model comparison, dataset overview, and student performance predictions.
 <<<<<<< HEAD
# Student Performance Prediction

This project uses PySpark to predict the `Performance Index` from five student
features. Its notebooks document the exploration, preprocessing, and three
regression workflows. A local Streamlit dashboard presents the results and
predicts a sample input using the best saved model.

## Run the project

Use Python 3.10 or later and Java 17 or later. From the project root, install
the dependencies:

```powershell
python -m pip install -r requirements.txt
```

The prepared Parquet files and trained models are already generated in this
project. To rebuild them or refresh the evaluation, run:

```powershell
python src\preprocessing.py
python src\model_training.py
python src\evaluation.py
```

Start the presentation dashboard from the project root:

```powershell
python -m streamlit run app.py --server.address 127.0.0.1
```

Streamlit opens the dashboard in your browser. Use the sidebar to navigate
between Dashboard, Predict Performance, Model Comparison, and About. The
prediction page uses the saved model with the lowest measured RMSE. The
dashboard does not train models automatically.

## Project outputs

- `data/train_data.parquet` and `data/test_data.parquet`: prepared 80/20 split.
- `models/`: saved Linear Regression, Random Forest, and Gradient Boosting
  models.
- `results/model_comparison.csv`: metrics calculated on the prepared test set.
- `notebooks/`: exploratory analysis and the original workflow.

Evaluation selects the best model by the lowest RMSE. Predictions are estimates
based on this dataset, not guarantees about individual student outcomes.
=======
# Student-Performance-Prediction
 A PySpark-based Student Performance Prediction project using Linear Regression, Random Forest, and Gradient Boosting. Features an interactive Streamlit dashboard with model comparison, dataset overview, and student performance predictions.
>>>>>>> efd26a7ab1fb4da37da4312722389ab9db99a5f3

