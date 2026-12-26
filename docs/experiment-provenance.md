# Historical experiment provenance (retrospective)

These are archived aggregate results, not a new experiment or a statement of
production fraud losses. Run `python -m fraud.experiment_audit` from the repository
root to reconcile all available confusion matrices, recall, precision, alert
counts and costs without downloading data. The audit cannot reconstruct ranking
metrics (AP/ROC-AUC) from a confusion matrix.

All three reports identify the same ULB CSV digest
`76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`.
All use the final 56,962 rows (75 positives); timestamp ties stay together.
The baseline records the start of this test period at elapsed time 145248 s.
The tuned reports record matching final split size and positives; the historical
code uses the same 80% chronological boundary. **The test was reused** for
all these comparisons. It is not a new independent confirmation.

| Report / selection | Configuration | Test AP | Recall | TP | FP | FN | Illustrative cost |
|---|---|---:|---:|---:|---:|---:|---:|
| Fixed 60/20/20, CatBoost comparator | depth 5, 300 iterations, raw | 0.7686 | 76.0% | 57 | 10 | 18 | 190 |
| Fixed 60/20/20, validation winner | balanced logistic, raw | 0.7437 | 73.3% | 55 | 21 | 20 | 221 |
| Tuned eight (50/10/10/10/20) | depth 4, 250 iterations, calibrated | 0.7288 | 78.7% | 59 | 42 | 16 | 202 |
| Expanded fourteen (50/10/10/10/20) | depth 4, 500 iterations, raw | 0.7704 | 69.3% | 52 | 5 | 23 | 235 |

The fixed comparison selected boosted and logistic candidates by validation
cost; balanced logistic cost 155 versus CatBoost 159 on validation, so the
test-only best CatBoost 190 was not the selected winner. The tuned runs
selected on development AP, refitted using the first two periods, then
reserved disjoint calibration and threshold periods. The expanded run's raw
and calibrated validation cost tied at 81; raw scores were kept. The thresholds
were 0.0662034383 (fixed CatBoost), 0.9995750260 (fixed balanced logistic),
0.0363153341 (tuned), and 0.0925380334 (expanded).

Cost = 10 × FN + FP; never-alert test cost = 750. The expanded run improved AP
relative to the tuned reference but incurred higher decision cost. Comparing
the cost of 190 with 202 is descriptive, not selection evidence; the fitting,
calibration and threshold protocols differ. The two-day data horizon and
sparse fraud labels limit confidence in all comparisons.

Source records / implementation revisions:

- [Fixed comparison](https://github.com/timspam556-debug/Fraud-Detection-System/blob/18147d8ec6da59990772bdfcfbab80542a29b992/results/real.json)
  and [implementation](https://github.com/timspam556-debug/Fraud-Detection-System/blob/18147d8ec6da59990772bdfcfbab80542a29b992/fraud/real.py).
- [Eight-candidate tuning](https://github.com/timspam556-debug/Fraud-Detection-System/blob/18147d8ec6da59990772bdfcfbab80542a29b992/results/tuned.json)
  and [implementation](https://github.com/timspam556-debug/Fraud-Detection-System/blob/18147d8ec6da59990772bdfcfbab80542a29b992/fraud/tune.py).
- [Expanded report](https://github.com/timspam556-debug/Fraud-Detection-System/blob/78f89f426802762f254c16852b873799ac2d39c8/results/experimental_chronological.json),
  [implementation](https://github.com/timspam556-debug/Fraud-Detection-System/blob/78f89f426802762f254c16852b873799ac2d39c8/fraud/tune.py)
  and [recorded CI run](https://github.com/timspam556-debug/Fraud-Detection-System/actions/runs/50044632922).

The Git commits identify immutable report and code revisions, not independently
verified training execution IDs for the older two reports.
