<p align="center">
  <img src="docs/assets/banner.svg" alt="Fraud Detection System — applied machine learning and risk scoring" width="100%" />
</p>

# Fraud Detection System

**An end-to-end ML engineering portfolio project for transaction risk scoring**, from chronological model evaluation and cost-sensitive decisions to reproducible experiments, explainability, drift monitoring and containerized inference.

[![CI](https://github.com/timspam556-debug/Fraud-Detection-System/actions/workflows/ci.yml/badge.svg)](https://github.com/timspam556-debug/Fraud-Detection-System/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![CatBoost](https://img.shields.io/badge/CatBoost-1.2.10-FFCC00)
![MLflow](https://img.shields.io/badge/MLflow-3.18-0194E2?logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-containerized-2496ED?logo=docker&logoColor=white)
![License MIT](https://img.shields.io/badge/License-MIT-22C55E)

## At a glance

| Real transactions | Average precision | ROC-AUC | Recall |
|---:|---:|---:|---:|
| 284,807 | 0.729 | 0.964 | 78.7% |

The tuned CatBoost model detects 59 of 75 fraud labels in a chronological holdout, with 42 false alerts. The project compares seven baselines, tunes eight configurations, evaluates uncertainty via 500 time-block bootstrap repetitions, and replays 5,000 held-out transactions. These are exploratory results on a public anonymized dataset, not production performance claims.

[Dashboard](docs/dashboard.html) · [Experiment results](results/tuned.json) · [API reference](docs/api.md) · [Release audit](docs/review.md)

![Aggregate experiment dashboard preview](docs/assets/dashboard-preview.svg)

## Engineering highlights

- **Chronological model selection without future-aware local fitting.** Random splits can leak later patterns into training. The [rolling evaluator](fraud/rolling.py) instead separates fit, development, calibration, threshold selection and test, keeping equal timestamps together. Three retrospective test windows contain 24, 33 and 75 fraud labels; the previously examined two-day dataset and unknown upstream PCA fitting period limit generalization.
- **Decision-cost optimization, not a fixed 0.5 cutoff.** The [threshold search](fraud/real.py) sorts scores once and scans cumulative true/false alerts by tied-score groups in O(n log n), including a no-alert policy. Calibration is learned on its own period and retained only if it lowers subsequent validation cost. In the [recorded experiments](docs/experiment-provenance.md), higher test AP (0.770 vs 0.729) came with worse illustrative decision cost (235 vs 202 at FN:FP = 10:1).
- **Bounded analyst capacity as a separate policy.** The [offline review simulation](fraud/review_budget.py) compares a threshold with per-hour top-K and capped-threshold selection. Across the three retrospective folds, capped LightGBM at K=20 found 101 frauds with 42 false alerts (cost 352), while pure top-50 found 110 with 740 false alerts (cost 960). [Methodology](docs/retrospective-validation.md): bucket caps reset per fold, top-K requires look-ahead, and the costs are hypothetical, not an online queue or bank loss estimate.

## Quickstart (no dataset required)

Python 3.12 is the tested runtime.

```sh
python -m venv .venv
# Activate the virtual environment for your shell.
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m fraud.train
```

The synthetic benchmark is independent of the real-data pipeline. See the real-data setup below for training the deployable model.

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

For a reconciliation of the historical reports, thresholds and illustrative decision costs, see [experiment provenance](docs/experiment-provenance.md).

A separate [rolling-origin validation protocol and manual-review simulation](docs/retrospective-validation.md) compares retrospective windows without treating them as a fresh independent test.

## Tuned model and serving

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -m fraud.tune
python -m fraud.explain
python -m fraud.drift
python -m fraud.api
```

The tuning pipeline uses five chronological periods (50/10/10/10/20): fit, hyperparameter selection, calibration, threshold selection and test. The published benchmark compared eight candidate configurations and selected CatBoost depth 4 by development AP. The current implementation expands the search from 8 to 14 candidates, adding standardized logistic regression (balanced and unweighted) and CatBoost depths 4–6 at 250 and 500 iterations. The archived GitHub Actions experiment selected CatBoost depth 4 / 500 iterations: test AP 0.7704, recall 69.3%, cost 235, versus the previous AP 0.7288, recall 78.7%, cost 202. This improves ranking AP but worsens decision cost. The follow-up experiment compared raw and calibrated scoring on the threshold-validation period: both achieved validation cost 81, so raw scoring was retained. The test metrics remained AP 0.7704, recall 69.3%, cost 235. This candidate is an exploratory ranking improvement, **not** a better cost-sensitive deployment model. Full observed metrics: [experimental benchmark](results/experimental_chronological.json). The published eight-candidate model remains the reference for cost-sensitive decisions (59 true alerts, 42 false alerts; cost 202). The held-out test period was also used in the earlier baseline comparison, so these results are exploratory, not a fresh final independent evaluation.

- [Tuning report](results/tuned.json)
- [SHAP global importance](results/shap.json) (development sample, raw logit units)
- [PSI drift report](results/drift.json) (fixed reference quantiles; 0.25 is a heuristic; drift in elapsed Time is expected by construction)

The API accepts a JSON object containing Time, Amount and V1–V28 at POST /score and returns model risk, threshold and flag (risk is calibrated only if the chosen artifact contains a calibrator). The model is trained locally and excluded from Git. SHA-256 provenance connects the model with the input dataset; analysis and replay reject a different dataset. Only load trusted joblib artifacts. This demo has no production authentication and does not make actual banking decisions.

## Reproduce and inspect

```mermaid
flowchart LR
    A[Validated transaction data] --> B[Chronological splits]
    B --> C[Model selection and refit]
    C --> D[Calibration]
    D --> E[Threshold selection]
    E --> F[Trusted model artifact]
    F --> G[REST API / Docker]
    F --> H[Replay and holdout evaluation]
    H --> I[Bootstrap / SHAP / PSI]
    I --> J[Dashboard and reports]
    H --> K[MLflow]
```

After training locally:

```sh
python -m fraud.analysis
python -m fraud.replay --limit 5000 --window 500
pip install -r requirements-tracking.txt
python -m fraud.tracking
python -m fraud.dashboard
# Run these servers in separate terminals:
mlflow ui --backend-store-uri sqlite:///mlflow.db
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

## Project layout

| Path | Purpose |
|---|---|
| `fraud/data.py`, `fraud/features.py` | Synthetic stream and point-in-time feature state |
| `fraud/real.py`, `fraud/tune.py` | Real-data benchmark and tuned chronological model |
| `fraud/inference.py`, `fraud/api.py` | Trusted artifact loading and local HTTP scoring |
| `fraud/explain.py`, `fraud/drift.py`, `fraud/analysis.py` | SHAP, PSI, ablations and uncertainty |
| `fraud/replay.py`, `fraud/tracking.py` | Offline transaction replay and MLflow |
| `results/`, `docs/`, `tests/` | Aggregate evidence, documentation and automated tests |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md), [CHANGELOG.md](CHANGELOG.md) and [LICENSE](LICENSE). The source code license does not grant rights to third-party datasets.
