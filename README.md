# Fraud Detection System

Experimental transaction risk scoring with chronological evaluation, point-in-time features, cost-sensitive decisions and reproducible baselines. Synthetic data is used initially; results do not establish real-world fraud detection performance.

Run `python -m fraud.train` and `python -m unittest discover -s tests`.

## Real transaction benchmark

Download [MLG-ULB Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and extract `creditcard.csv` into `data/`. Raw data is excluded from Git.

```sh
pip install -r requirements.txt -r requirements-boosters.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -m fraud.real
```

The experiment uses 284,807 anonymized transactions (492 positives). Chronological splits keep equal timestamps together; preprocessing is fitted on training data only. Thresholds minimize an illustrative cost on validation (FN=10, FP=1). The final model is selected by validation cost.

| Model | Test average precision | Test recall | Test cost |
|---|---:|---:|---:|
| Logistic | .693 | .800 | 219 |
| Balanced logistic | .744 | .733 | 221 |
| HistGradientBoosting | .274 | .547 | 396 |
| Balanced HistGradientBoosting | .758 | .747 | 206 |
| CatBoost | .769 | .760 | 190 |
| LightGBM | .064 | .240 | 621 |
| XGBoost | .610 | .707 | 238 |

Selected on validation: balanced HistGradientBoosting. No-alert test cost: 750. Detailed results and dataset SHA-256 are in [results/real.json](results/real.json). The test set has only 75 positive examples, and the data spans two days; estimates have substantial uncertainty. These are initial fixed-parameter comparisons, not tuned model rankings or bank savings estimates. The PCA columns do not expose customer IDs or merchant history, so the synthetic history-feature pipeline is a separate experiment.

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
- [PSI drift report](results/drift.json) (fixed reference quantiles; 0.25 is a heuristic)

The API accepts a JSON object containing Time, Amount and V1–V28 at POST /score and returns calibrated risk, threshold and flag. The model is trained locally and excluded from Git. Only load trusted joblib artifacts. This demo has no production authentication and does not make actual banking decisions.
