"""Retrospective rolling-origin experiments; only aggregate metrics are saved."""
import argparse
import json
import importlib.metadata
import platform
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from fraud.real import COLS, load_transactions, dataset_sha256, chronological_boundaries, metrics, threshold_on_validation
from fraud.train import cost

# Fixed before fitting; boundaries move left to keep identical timestamps together.
WINDOWS = (
    (.30, .40, .50, .60, .70),
    (.40, .50, .60, .70, .80),
    (.50, .60, .70, .80, 1.00),
)


def split_windows(df):
    result = []
    times = df.Time.to_numpy()
    if np.any(times[1:] < times[:-1]):
        raise ValueError("timestamps must be sorted")
    previous_end = None
    for fractions in WINDOWS:
        end = len(df) if fractions[-1] == 1 else None
        cuts = chronological_boundaries(df, fractions if end is None else fractions[:-1], require_classes=False)
        if end is not None:
            cuts.append(end)
        parts = [slice(a,b) for a,b in zip([0,*cuts[:-1]], cuts)]
        if len(parts) != 5 or any(df.Class.iloc[p].nunique() != 2 for p in parts):
            raise ValueError("each fit/development/calibration/threshold/test period needs both classes")
        if previous_end is not None and parts[-1].start != previous_end:
            raise ValueError("test windows must be consecutive and disjoint")
        previous_end = parts[-1].stop
        for left,right in zip(parts[:-1],parts[1:]):
            if times[left.stop-1] >= times[right.start]:
                raise ValueError("timestamp overlap")
        result.append(parts)
    return result


def candidate_families():
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    return {
        "logistic": [(str(w),lambda w=w:make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000,class_weight=w))) for w in (None,"balanced")],
        "catboost": [(f"depth_{d}_iter_{n}",lambda d=d,n=n:CatBoostClassifier(depth=d,iterations=n,verbose=False,thread_count=2,random_seed=42,allow_writing_files=False)) for d,n in ((4,250),(5,300))],
        "lightgbm": [(str(w),lambda w=w:LGBMClassifier(n_estimators=200,num_leaves=15,verbosity=-1,n_jobs=2,random_state=42,class_weight=w)) for w in (None,"balanced")],
    }


def score_summary(p):
    p = np.asarray(p)
    return dict(count=len(p),unique=int(len(np.unique(p))),
                near_zero=int((p<1e-6).sum()), near_one=int((p>1-1e-6).sum()),
                quantiles=np.quantile(p,[0,.01,.5,.99,1]).tolist())


def _logits(p):
    p=np.clip(p,1e-7,1-1e-7)
    return np.log(p/(1-p)).reshape(-1,1)


def evaluate_window(df, parts, families, budget_callback=None):
    fit,dev,cal,val,test = parts
    x=df[COLS]; y=df.Class.to_numpy(dtype=int)
    stage = {name:dict(start=int(p.start),stop_exclusive=int(p.stop),
                       start_time=float(df.Time.iloc[p.start]),end_time_inclusive=float(df.Time.iloc[p.stop-1]),
                       rows=int(p.stop-p.start),positives=int(y[p].sum()))
             for name,p in zip(("fit","development","calibration","threshold","test"),parts)}
    report={"periods":stage,"models":{}}
    for family, options in families.items():
        scores={}
        diagnostics={}
        for name,factory in options:
            model=factory().fit(x.iloc[fit],y[fit])
            raw=model.predict_proba(x.iloc[dev])[:,1]
            scores[name]=float(average_precision_score(y[dev],raw))
            diagnostics[name]={"development":score_summary(raw),
                               "fit_positives":int(y[fit].sum()),
                               "fit_negatives":int(len(y[fit])-y[fit].sum()),
                               "weight_policy":getattr(model,"class_weight",None)}
            if family=="lightgbm" and model.class_weight=="balanced":
                diagnostics[name]["fit_balanced_class_weights"]={
                    "positive":float(len(y[fit])/(2*y[fit].sum())),
                    "negative":float(len(y[fit])/(2*(len(y[fit])-y[fit].sum())))}
        selected=max(scores,key=scores.get)
        model=dict(options)[selected]().fit(x.iloc[:dev.stop],y[:dev.stop])
        cal_raw=model.predict_proba(x.iloc[cal])[:,1]
        calibrator=LogisticRegression(C=1000).fit(_logits(cal_raw),y[cal])
        def predict(p):
            return calibrator.predict_proba(_logits(p))[:,1]
        raw=model.predict_proba(x.iloc[val])[:,1]
        calibrated=predict(raw)
        t_raw=threshold_on_validation(y[val],raw)
        t_cal=threshold_on_validation(y[val],calibrated)
        cost_raw=cost(y[val],raw,t_raw)
        cost_cal=cost(y[val],calibrated,t_cal)
        use_cal=cost_cal<cost_raw
        threshold=t_cal if use_cal else t_raw
        test_raw=model.predict_proba(x.iloc[test])[:,1]
        p=predict(test_raw) if use_cal else test_raw
        result=dict(selected=selected,development_ap=scores,diagnostics=diagnostics,
                    refit_positives=int(y[:dev.stop].sum()),
                    refit_negatives=int(dev.stop-y[:dev.stop].sum()),
                    threshold=float(threshold),calibrated=bool(use_cal),
                    validation_raw_cost=float(cost_raw),validation_calibrated_cost=float(cost_cal),
                    test_scores=score_summary(p),test=metrics(y[test],p,threshold))
        if budget_callback is not None:
            result["review_budgets"]=budget_callback(df.Time.to_numpy()[test],y[test],p,threshold)
        report["models"][family]=result
    return report


def run(path, families=None, budget_callback=None):
    df=load_transactions(path)
    windows=split_windows(df)
    if families is None:
        families=candidate_families()
    import sklearn, pandas
    report=dict(data_scope="retrospective; historical dataset previously examined",
                sha256=dataset_sha256(path),seed=42,window_fractions=WINDOWS,
                python=platform.python_version(),numpy=np.__version__,pandas=pandas.__version__,
                sklearn=sklearn.__version__,false_negative_cost=10,false_positive_cost=1,
                windows=[evaluate_window(df,parts,families,budget_callback) for parts in windows])
    if budget_callback is not None:
        from fraud.review_budget import compare_policy_costs
        report["retrospective_policy_comparison"]=compare_policy_costs(report["windows"])
    if "catboost" in families:
        report["catboost"]=importlib.metadata.version("catboost")
    if "lightgbm" in families:
        report["lightgbm"]=importlib.metadata.version("lightgbm")
    report["thread_configuration"]={"catboost":2,"lightgbm":2}
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",default="data/creditcard.csv")
    parser.add_argument("--output",type=Path,default=Path("results/rolling.json"))
    parser.add_argument("--review-budgets",action="store_true",help="include offline review-capacity simulation")
    args=parser.parse_args()
    from fraud.review_budget import review_budgets
    report=run(args.data,budget_callback=review_budgets if args.review_budgets else None)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(report,indent=2)+"\n")
    print(args.output)
