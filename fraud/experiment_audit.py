"""Audit published aggregate reports without needing raw transactions."""
import argparse
import json
from pathlib import Path
from math import isclose

SOURCE = "https://github.com/timspam556-debug/Fraud-Detection-System"
BASE_REV = "18147d8ec6da59990772bdfcfbab80542a29b992"
EXP_REV = "78f89f426802762f254c16852b873799ac2d39c8"


def checked_row(metrics, threshold, split):
    """Check all counts and the illustrative FN=10, FP=1 policy."""
    (tn, fp), (fn, tp) = metrics["confusion"]
    if any(type(n) is not int or n < 0 for n in (tn, fp, fn, tp)):
        raise ValueError("invalid confusion counts")
    actual = {
        "cost": 10 * fn + fp,
        "recall": tp / (tp + fn) if tp + fn else 0,
        "precision": tp / (tp + fp) if tp + fp else 0,
        "alerts": tp + fp,
    }
    if tn + fp + fn + tp != split["size"] or fn + tp != split["positives"]:
        raise ValueError("confusion does not match test split")
    if any(not isclose(actual[k], metrics[k]) for k in actual):
        raise ValueError("reported decision metrics do not match confusion")
    return dict(threshold=threshold, average_precision=metrics["average_precision"],
                tn=tn, fp=fp, fn=fn, tp=tp, **actual)


def audit(results):
    def load(name):
        return json.loads((results / name).read_text())
    baseline = load("real.json")
    tuned = load("tuned.json")
    expanded = load("experimental_chronological.json")
    if baseline["sha256"] != tuned["dataset_sha256"] or baseline["sha256"] != expanded["dataset_sha256"]:
        raise ValueError("dataset digest mismatch")
    if baseline["false_negative_cost"] != 10 or baseline["false_positive_cost"] != 1:
        raise ValueError("unexpected historical cost assumption")
    split = baseline["splits"][-1]
    if tuned["splits"][-1] != split or expanded["splits"][-1] != split:
        raise ValueError("different reported test sizes")
    records = []
    for model, report in baseline["models"].items():
        records.append(dict(run="fixed-60-20-20", model=model,
                            validation_cost=checked_row(report["validation"],report["threshold"],baseline["splits"][1])["cost"],
                            **checked_row(report["test"], report["threshold"],split)))
    for run, report in (("tuned-eight", tuned),("expanded-fourteen", expanded)):
        records.append(dict(run=run, model=report["selected"],
                            **checked_row(report["test"],report["threshold"],split)))
    win = min(baseline["models"], key=lambda k:baseline["models"][k]["validation"]["cost"])
    if win != baseline["selected_by_validation_cost"]:
        raise ValueError("selection does not match validation")
    return dict(dataset_sha256=baseline["sha256"], test_split=split,
                test_start_time=baseline["time_boundaries"][-1],
                test_reused=True, cost_formula="10*FN+FP", rows=records,
                fixed_selected_by_validation=win,
                fixed_source=f"{SOURCE}/blob/{BASE_REV}/results/real.json",
                tuned_source=f"{SOURCE}/blob/{BASE_REV}/results/tuned.json",
                expanded_source=f"{SOURCE}/blob/{EXP_REV}/results/experimental_chronological.json",
                expanded_ci=expanded["source_run"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    print(json.dumps(audit(args.results),indent=2))


if __name__ == "__main__":
    main()
