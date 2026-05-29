# Fraud Detection System with End-to-End AutoML

A production-ready machine learning system that automatically builds, evaluates, and deploys fraud detection models.

---

## Project Structure

```
fraud_detection_automl/
├── __init__.py          # Package init
├── config.py            # Central configuration
├── logger.py            # Logging setup
├── data_generator.py    # Synthetic dataset generator
├── preprocessor.py      # Data cleaning, encoding, scaling, SMOTE
├── feature_selector.py  # Correlation, importance, mutual-info filters
├── models.py            # Model definitions + hyperparameter grids
├── automl.py            # AutoML engine (train, tune, select best)
├── evaluator.py         # Test-set evaluation + threshold tuning
├── visualizer.py        # All plots (confusion matrix, ROC, PR, etc.)
├── model_store.py       # Save / load models with joblib
├── monitor.py           # Prediction logging, alerts, drift detection
├── reporter.py          # HTML summary report generator
├── api.py               # FastAPI REST service
├── dashboard.py         # Streamlit interactive dashboard
└── pipeline.py          # End-to-end orchestrator (main entry point)

data/                    # Auto-created — stores transactions.csv
models/                  # Auto-created — stores .joblib model files
reports/                 # Auto-created — stores plots and HTML report
logs/                    # Auto-created — stores .log files
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the full AutoML pipeline

```bash
# Generate synthetic data + train all models + produce report
python -m fraud_detection_automl.pipeline

# Use your own CSV dataset
python -m fraud_detection_automl.pipeline --csv path/to/data.csv

# Use grid search instead of random search
python -m fraud_detection_automl.pipeline --strategy grid

# Larger synthetic dataset
python -m fraud_detection_automl.pipeline --samples 50000
```

### 3. Launch the Streamlit dashboard

```bash
streamlit run fraud_detection_automl/dashboard.py
```

### 4. Start the REST API

```bash
uvicorn fraud_detection_automl.api:app --host 0.0.0.0 --port 8000 --reload
```

API docs available at: http://localhost:8000/docs

---

## API Endpoints

| Method | Endpoint          | Description                    |
|--------|-------------------|--------------------------------|
| GET    | `/health`         | Health check                   |
| POST   | `/predict`        | Score a single transaction     |
| POST   | `/predict/batch`  | Score a batch of transactions  |
| GET    | `/models`         | List saved models              |

### Example request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": {"V1": -1.36, "V2": -0.07, "Amount": 149.62, "Time": 0},
    "threshold": 0.5
  }'
```

---

## Models Evaluated

| Model               | Tuning Method        |
|---------------------|----------------------|
| Logistic Regression | RandomizedSearchCV   |
| Decision Tree       | RandomizedSearchCV   |
| Random Forest       | RandomizedSearchCV   |
| Gradient Boosting   | RandomizedSearchCV   |
| XGBoost             | RandomizedSearchCV   |
| SVM                 | RandomizedSearchCV   |
| Isolation Forest    | Unsupervised baseline|

---

## Configuration

Edit `fraud_detection_automl/config.py` to change:

- `RANDOM_SEED` — reproducibility seed
- `TEST_SIZE` / `VAL_SIZE` — data split ratios
- `SCALER` — `"standard"` or `"minmax"`
- `HANDLE_IMBALANCE` — enable/disable SMOTE
- `PCA_COMPONENTS` — enable PCA dimensionality reduction
- `SCORING_METRIC` — primary metric for model selection (`"f1"`, `"roc_auc"`, etc.)
- `FRAUD_THRESHOLD` — probability threshold for fraud alerts
- `N_ITER_RANDOM` — iterations for RandomizedSearchCV

---

## Output

After running the pipeline you will find:

- `models/best_model.joblib` — best trained model
- `models/preprocessor.joblib` — fitted preprocessor
- `reports/automl_report.html` — full HTML report
- `reports/*.png` — confusion matrix, ROC, PR, feature importance plots
- `logs/predictions.jsonl` — prediction audit log
