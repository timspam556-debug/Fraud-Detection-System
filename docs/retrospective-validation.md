# Rolling-origin validation and manual review capacity

Dataset: [ULB/Worldline credit card fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), licensed as Open Database / Database Contents; raw data stays local. The existing public benchmark workflow retrieves the same CSV from TensorFlow storage. The report stores a SHA-256 digest.

This protocol is a **retrospective reanalysis** of the same ULB dataset, not
a fresh test set. Fixed row-fraction test windows are 60–70%, 70–80% and
80–100%; all boundaries move left to keep identical timestamps together.
Each rolling fold has five chronological stages: model fit, development
selection by AP, calibration, threshold selection and test. The next fold may
reuse earlier outcomes as past data, but its test interval does not overlap.
Empty or single-class stages fail explicitly rather than silently dropping a
fold. The split and label counts are logged in the aggregate report.

Compare standardized logistic regression and CatBoost, selecting candidate
configurations on each fold's development set and refitting on fit +
development. LightGBM unweighted and balanced candidates have development
score diagnostics (unique scores, quantiles, saturation and class counts).
Calibration is fitted on its own period; compare raw/calibrated thresholds on
the following period, preferring raw on ties. The test only measures the frozen
model and threshold. AP, ROC-AUC, precision, recall and confusion counts are
reported with an illustrative cost of 10×FN + FP.

```sh
pip install -r requirements.txt -r requirements-boosters.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -m fraud.rolling --data data/creditcard.csv --review-budgets
```

The optional manual-review simulation compares the uncapped threshold with
a threshold followed by a cap and pure top-K per one-hour elapsed-time
bucket, at capacities 5, 20 and 50. Score ties are resolved by input row order.
Each policy reports true and false alerts, missed fraud and recall, at FN:FP
cost ratios 1, 5, 10 and 20. The aggregated policy comparison is descriptive:
selecting a cheaper policy after looking at these test periods would require
further independent validation. Top-K uses the whole bucket's scores and
would require delayed review or a different online queue policy. Partial
boundary buckets are included under the same cap. The cost is hypothetical,
not estimated bank losses; the original two-day dataset cannot support
long-term drift or production guarantees.

No transaction-level rows or predictions are written to the output.
