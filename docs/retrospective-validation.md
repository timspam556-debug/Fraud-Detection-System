# Rolling-origin validation and manual review capacity

Dataset: [ULB/Worldline credit card fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), licensed as Open Database / Database Contents; raw data stays local. The existing public benchmark workflow retrieves the same CSV from TensorFlow storage. The report stores a SHA-256 digest.

This protocol is a **retrospective reanalysis** of the same ULB dataset, not
a fresh test set. Fixed row-fraction test windows are 60–70%, 70–80% and
80–100%; all boundaries move left to keep identical timestamps together.
Each rolling fold has five chronological stages: model fit, development
selection by AP, calibration, threshold selection and test. The next fold may
reuse earlier outcomes as past data, but its test interval does not overlap.
The anonymized upstream PCA features V1–V28 were supplied already transformed;
we do not know the original PCA fitting period. Only local preprocessing and
model fitting are verified past-only, not the upstream feature provenance.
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

## Observed aggregate results

A single CPU run used the exact published input digest, Python 3.12.16,
NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, CatBoost 1.2.10 and LightGBM
4.7.0. OpenBLAS/MKL threads were limited to 1, OMP and boosters to 2.
The command above generated [rolling.json](../results/rolling.json); no seed
repeat or independent future dataset is claimed.

| Fold / held-out rows | Fraud labels | Family | AP | Precision | Recall | FP | FN | Cost (10:1) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 1 / 28,482 | 24 | logistic | 0.4752 | 0.405 | 0.625 | 22 | 9 | 112 |
| 1 / 28,482 | 24 | catboost | 0.5412 | 0.370 | 0.708 | 29 | 7 | 99 |
| 1 / 28,482 | 24 | lightgbm | 0.6588 | 0.548 | 0.708 | 14 | 7 | 84 |
| 2 / 28,481 | 33 | logistic | 0.8042 | 0.540 | 0.818 | 23 | 6 | 83 |
| 2 / 28,481 | 33 | catboost | 0.7905 | 0.743 | 0.788 | 9 | 7 | 79 |
| 2 / 28,481 | 33 | lightgbm | 0.8055 | 0.788 | 0.788 | 7 | 7 | 77 |
| 3 / 56,962 | 75 | logistic | 0.7437 | 0.864 | 0.680 | 8 | 24 | 248 |
| 3 / 56,962 | 75 | catboost | 0.7288 | 0.584 | 0.787 | 42 | 16 | 202 |
| 3 / 56,962 | 75 | lightgbm | 0.7785 | 0.734 | 0.773 | 21 | 17 | 191 |

### LightGBM diagnostic

In all three development stages the unweighted model produced almost entirely
saturated predictions, with only 16, 10 and 5 distinct scores, respectively.
Balanced class weights were selected on development AP in every fold; the
positive training counts were 204, 241 and 269. The `weight_policy` diagnostic is for LightGBM's direct estimator; logistic's weighting is identified by its candidate name (the estimator is nested in a pipeline). Balanced variants produced
26,840, 26,553 and 26,870 distinct development scores, respectively, and
development AP rose from 0.2298 to 0.7834, 0.1453 to 0.7682 and 0.1860 to
0.7080. This supports investigating class imbalance and score saturation as
contributors to the weak historical LightGBM result. It does not isolate a
causal mechanism or directly reproduce the old 60/20/20 run. The new folds'
balanced results are retrospective, not independent evidence of promotion to
production.

### Capacity results across folds

Each fold begins a new budget simulation, including its partial boundary
buckets; aggregate totals below sum fold-level outcomes, not a continuous
one-hour production queue. Observed folds had 17 fold-buckets but only 15
unique elapsed-hour buckets, because hours 36 and 40 span fold boundaries.
Thus cap 5 allows up to 85 reviews over the fold simulations, rather than a
continuous global cap of 75; the aggregated comparison cannot be used to
claim a global review-capacity guarantee. There are 132 positive labels across the three
nonoverlapping folds. Capped threshold may leave capacity unused.

| Model | Cap per hour/fold | Policy | TP | FP | Recall | Cost 10:1 |
|---|---:|---|---:|---:|---:|---:|
| logistic | 5 | threshold capped | 55 | 18 | 0.417 | 788 |
| logistic | 5 | top k | 57 | 28 | 0.432 | 778 |
| logistic | 20 | threshold capped | 93 | 53 | 0.705 | 443 |
| logistic | 20 | top k | 104 | 236 | 0.788 | 516 |
| logistic | 50 | threshold capped | 93 | 53 | 0.705 | 443 |
| logistic | 50 | top k | 109 | 741 | 0.826 | 971 |
| catboost | 5 | threshold capped | 58 | 20 | 0.439 | 760 |
| catboost | 5 | top k | 58 | 27 | 0.439 | 767 |
| catboost | 20 | threshold capped | 102 | 79 | 0.773 | 379 |
| catboost | 20 | top k | 104 | 236 | 0.788 | 516 |
| catboost | 50 | threshold capped | 102 | 80 | 0.773 | 380 |
| catboost | 50 | top k | 107 | 743 | 0.811 | 993 |
| lightgbm | 5 | threshold capped | 62 | 12 | 0.470 | 712 |
| lightgbm | 5 | top k | 62 | 23 | 0.470 | 723 |
| lightgbm | 20 | threshold capped | 101 | 42 | 0.765 | 352 |
| lightgbm | 20 | top k | 105 | 235 | 0.795 | 505 |
| lightgbm | 50 | threshold capped | 101 | 42 | 0.765 | 352 |
| lightgbm | 50 | top k | 110 | 740 | 0.833 | 960 |

At the modeled 10:1 ratio, LightGBM's capped-threshold policy had descriptive
cost 712, 352 and 352 at capacities 5, 20 and 50; it also had the lowest total
cost among these tested candidates at every evaluated ratio 1, 5, 10 and 20.
Thus no change of the lowest-cost family is demonstrated within the chosen
range. More reviews do not always help: pure top-50 finds 110 frauds but adds
740 false alerts; capped threshold at 20 finds 101 frauds with 42 false
alerts. Pure top-50 only beats that capped policy if the cost of a missed
fraud exceeds (740−42)/(110−101) ≈ 77.6 times a false alert, holding all
observed counts fixed. This is a hypothetical break-even of two fixed
retrospective policies, not a forecast or a threshold optimized for that cost.

These results separate model ranking from constrained decision cost. Use
them as an engineering diagnostic; selecting a new deployment model on
the same old test periods requires subsequent independent validation.
