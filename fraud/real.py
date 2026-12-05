"""Chronological benchmark on the ULB credit-card dataset; no raw data is committed."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, confusion_matrix
from fraud.train import cost

COLS = ["Time", *[f"V{i}" for i in range(1,29)], "Amount"]

def threshold_on_validation(y, p):
    # Include the no-alert policy and evaluate score groups together.
    order = np.argsort(-p, kind="stable")
    y, p = np.asarray(y)[order], np.asarray(p)[order]
    ends = np.flatnonzero(np.r_[p[:-1] != p[1:], True])
    tp = np.cumsum(y)[ends]
    fp = ends + 1 - tp
    costs = 10*(y.sum()-tp)+fp
    i = int(np.argmin(costs))
    return float(p[ends[i]]) if costs[i] < 10*y.sum() else float(np.nextafter(1.,2.))

def metrics(y,p,t):
    pred = p >= t
    return dict(average_precision=float(average_precision_score(y,p)), roc_auc=float(roc_auc_score(y,p)),
                precision=float(precision_score(y,pred,zero_division=0)), recall=float(recall_score(y,pred,zero_division=0)),
                alerts=int(pred.sum()), cost=cost(y,p,t), confusion=confusion_matrix(y,pred,labels=[0,1]).tolist())

def load_transactions(path):
    """Validate the dataset before sorting, preserving stable order for ties."""
    df = pd.read_csv(path)
    if (set(df.columns) != set(COLS + ["Class"]) or df.empty
            or not all(pd.api.types.is_numeric_dtype(df[c]) for c in df)
            or not np.isfinite(df.to_numpy()).all()
            or not set(df.Class.unique()) <= {0, 1}
            or (df[["Time", "Amount"]] < 0).any().any()):
        raise ValueError("unexpected dataset schema or values")
    return df.sort_values("Time", kind="stable").reset_index(drop=True)


def chronological_boundaries(df, fractions, require_classes=True):
    times = df.Time.to_numpy()
    cuts = [int(np.searchsorted(times, times[int(len(df)*f)], side="left"))
            for f in fractions]
    parts = np.split(df.Class.to_numpy(), cuts)
    if any(len(z) == 0 or (require_classes and len(np.unique(z)) != 2) for z in parts):
        raise ValueError("chronological splits must be nonempty and contain both classes when required")
    return cuts


def dataset_sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(path):
    df = load_transactions(path)
    a, b = chronological_boundaries(df, (.6, .8))
    times = df.Time.to_numpy()
    x = df[COLS]
    y = df.Class.to_numpy(dtype=int)
    models={
        "logistic":make_pipeline(StandardScaler(),LogisticRegression(max_iter=500)),
        "logistic_balanced":make_pipeline(StandardScaler(),LogisticRegression(max_iter=500,class_weight="balanced")),
        "hist_gradient_boosting":HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,random_state=42,early_stopping=False),
        "hist_gradient_boosting_balanced":HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,class_weight="balanced",random_state=42,early_stopping=False),
    }
    # Optional external boosters are compared with the identical split.
    try:
        from catboost import CatBoostClassifier
        models["catboost"]=CatBoostClassifier(iterations=300,depth=5,verbose=False,thread_count=2,random_seed=42,allow_writing_files=False)
    except ImportError: pass
    try:
        from lightgbm import LGBMClassifier
        models["lightgbm"]=LGBMClassifier(n_estimators=200,num_leaves=15,verbosity=-1,n_jobs=2,random_state=42)
    except ImportError: pass
    try:
        from xgboost import XGBClassifier
        models["xgboost"]=XGBClassifier(n_estimators=200,max_depth=4,n_jobs=2,random_state=42,eval_metric="logloss")
    except ImportError: pass
    report={"dataset":"ULB creditcard.csv","sha256":dataset_sha256(path),
            "rows":len(df),"positives":int(y.sum()),"splits":[{"size":len(z),"positives":int(z.sum())} for z in (y[:a],y[a:b],y[b:])],
            "time_boundaries":[float(times[a]),float(times[b])],"false_negative_cost":10,"false_positive_cost":1,
            "never_flag_cost":int(10*y[b:].sum()),"models":{}}
    for name,model in models.items():
        model.fit(x.iloc[:a],y[:a])
        val=model.predict_proba(x.iloc[a:b])[:,1]
        t=threshold_on_validation(y[a:b],val)
        test=model.predict_proba(x.iloc[b:])[:,1]
        report["models"][name]={"threshold":t,"validation":metrics(y[a:b],val,t),"test":metrics(y[b:],test,t)}
        print(name,report["models"][name]["test"],flush=True)
    report["selected_by_validation_cost"]=min(report["models"],key=lambda k:report["models"][k]["validation"]["cost"])
    return report

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",default="data/creditcard.csv")
    args=parser.parse_args()
    report=run(args.data)
    Path("results").mkdir(exist_ok=True)
    Path("results/real.json").write_text(json.dumps(report,indent=2)+"\n")
