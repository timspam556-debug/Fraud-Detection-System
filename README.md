# Fraud Detection System

Experimental transaction risk scoring with chronological evaluation, point-in-time features, cost-sensitive decisions and reproducible baselines. Synthetic data is used initially; results do not establish real-world fraud detection performance.

Run `python -m fraud.train` and `python -m unittest discover -s tests`.

## Real transaction benchmark

Download [MLG-ULB Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and extract `creditcard.csv` into `data/`. Raw data is excluded from Git.

```sh
pip install -r requirements.txt -r requirements-boosters.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -m fraud.real
```

The experiment uses 284,807 anonymized transactions (492 positives). Chronological splits keep equal timestamps together; preprocessing is fitted on training data only. Thresholds minimize an illustrative cost on validation (FN=10, FP=1). The baseline winner is selected by validation cost. HistGradientBoosting internal random early stopping is disabled to preserve a fixed training protocol.

| Model | Test average precision | Test recall | Test cost |
|---|---:|---:|---:|
| Logistic | 0.693 | 0.800 | 219 |
| Balanced logistic | 0.744 | 0.733 | 221 |
| HistGradientBoosting | 0.001 | 0.000 | 750 |
| Balanced HistGradientBoosting | 0.777 | 0.747 | 203 |
| CatBoost | 0.769 | 0.760 | 190 |
| LightGBM | 0.040 | 0.227 | 661 |
| XGBoost | 0.610 | 0.707 | 238 |

Selected on validation: balanced logistic regression. No-alert test cost: 750. Detailed results and dataset SHA-256 are in [results/real.json](results/real.json). The test set has only 75 positive examples, and the data spans two days; estimates have substantial uncertainty. These are initial fixed-parameter comparisons, not tuned model rankings or bank savings estimates. The PCA columns do not expose customer IDs or merchant history, so the synthetic history-feature pipeline is a separate experiment.

## Tuned model and serving

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -m fraud.tune
python -m fraud.explain
python -m fraud.drift
python -m fraud.api
```

The tuning pipeline uses five chronological periods (50/10/10/10/20): fit, hyperparameter selection, calibration, threshold selection and test. Eight candidate configurations were compared; CatBoost depth 4 was selected by development AP. Test AP is 0.729, recall 78.7%, cost 202 (59 true alerts, 42 false alerts). Calibration slightly worsened Brier score; no improvement is claimed. The held-out test period was also used in the earlier baseline comparison, so these results are exploratory, not a fresh final independent evaluation.

- [Tuning report](results/tuned.json)
- [SHAP global importance](results/shap.json) (development sample, raw logit units)
- [PSI drift report](results/drift.json) (fixed reference quantiles; 0.25 is a heuristic; drift in elapsed Time is expected by construction)

The API accepts a JSON object containing Time, Amount and V1–V28 at POST /score and returns calibrated risk, threshold and flag. The model is trained locally and excluded from Git. SHA-256 provenance connects the model with the input dataset; analysis and replay reject a different dataset. Only load trusted joblib artifacts. This demo has no production authentication and does not make actual banking decisions.

## Reproduce and inspect

[![CI](https://github.com/timspam556-debug/Fraud-Detection-System/actions/workflows/ci.yml/badge.svg)](https://github.com/timspam556-debug/Fraud-Detection-System/actions/workflows/ci.yml)

```mermaid
flowchart LR
    A[Chronological data] --> B[Fit and tune]
    B --> C[Calibrate and select threshold]
    C --> D[Risk API]
    C --> E[Offline reports]
    E --> F[Dashboard and MLflow]
```

After training locally:

```sh
python -m fraud.analysis
python -m fraud.replay --limit 5000 --window 500
pip install -r requirements-tracking.txt
python -m fraud.tracking
mlflow ui --backend-store-uri sqlite:///mlflow.db
python -m fraud.dashboard
python -m http.server --directory docs 8000
```

Open http://localhost:8000/dashboard.html for the aggregate-only dashboard.
The ablations use a fixed uncalibrated CatBoost configuration and independently selected thresholds; they are sensitivity checks, not model selection. Bootstrap intervals resample contiguous test blocks and are conditional on the fitted model, not uncertainty across model retraining. Replay measures local sequential scoring, not network latency or production throughput.

## Container smoke test

```sh
docker build -t fraud-demo .
docker run --rm -p 127.0.0.1:8080:8080 -v "$PWD/artifacts/model.joblib:/app/artifacts/model.joblib:ro" fraud-demo
curl http://localhost:8080/health
```

CI trains a separate synthetic fixture for the Docker smoke test (no dataset or trained real model required). The synthetic fixture is not suitable for fraud scoring.

## Review notes
See [release audit](docs/review.md) for the findings and residual limitations.

The baseline report was regenerated after disabling automatic random early stopping in HistGradientBoosting. The tuned model uses the same chronological protocol as before. The test period has been examined repeatedly; a genuinely independent future dataset is required for confirmatory evaluation. The replay is a sequential offline simulation, not a broker or production stream.
