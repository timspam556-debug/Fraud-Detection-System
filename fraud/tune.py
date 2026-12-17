"""Nested chronological development splits; holdout is never used to fit or select."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, brier_score_loss
from catboost import CatBoostClassifier
from fraud.real import COLS, metrics, threshold_on_validation, load_transactions, chronological_boundaries, dataset_sha256

def run(path):
    df=load_transactions(path)
    x=df[COLS]; y=df.Class.to_numpy(dtype=int); times=df.Time.to_numpy()
    a,b,c,d=chronological_boundaries(df,(.5,.6,.7,.8))
    candidates=[]
    for leaves in (7,15,31):
        for lr in (.03,.1):
            candidates.append((f"hist_{leaves}_{lr}",HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=leaves,learning_rate=lr,class_weight="balanced",random_state=42,early_stopping=False)))
    candidates.extend([
        ("logistic_balanced", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))),
        ("logistic", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
    ])
    for depth in (4,5,6):
        candidates.append((f"cat_{depth}",CatBoostClassifier(iterations=250,depth=depth,verbose=False,thread_count=2,random_seed=42,allow_writing_files=False)))
    scores={}
    best=None
    for name,model in candidates:
        model.fit(x.iloc[:a],y[:a])
        score=float(average_precision_score(y[a:b],model.predict_proba(x.iloc[a:b])[:,1]))
        scores[name]=score
        print(name,score,flush=True)
        if best is None or score>best[0]: best=(score,name,model)
    _,name,model=best
    model.fit(x.iloc[:b],y[:b])
    def logits(p):
        p=np.clip(p,1e-7,1-1e-7)
        return np.log(p/(1-p)).reshape(-1,1)
    calibrator=LogisticRegression(C=1000).fit(logits(model.predict_proba(x.iloc[b:c])[:,1]),y[b:c])
    def calibrated(X): return calibrator.predict_proba(logits(model.predict_proba(X)[:,1]))[:,1]
    t=threshold_on_validation(y[c:d],calibrated(x.iloc[c:d]))
    raw=model.predict_proba(x.iloc[d:])[:,1]; p=calibrated(x.iloc[d:])
    report={"dataset_sha256":dataset_sha256(path),"selected":name,"selection_metric":"validation average precision", "selection_policy":"Select on development only; calibration and threshold use disjoint later periods","candidates":scores,
            "splits":[{"size":len(z),"positives":int(z.sum())} for z in (y[:a],y[a:b],y[b:c],y[c:d],y[d:])],
            "threshold":t,"test":metrics(y[d:],p,t),"raw_brier":float(brier_score_loss(y[d:],raw)),
            "calibrated_brier":float(brier_score_loss(y[d:],p))}
    Path("artifacts").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    joblib.dump({"model":model,"calibrator":calibrator,"threshold":t,"columns":COLS,"dataset_sha256":report["dataset_sha256"]}, "artifacts/model.joblib")
    report["artifact_sha256"]=dataset_sha256("artifacts/model.joblib")
    Path("results/tuned.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--data",default="data/creditcard.csv")
    run(parser.parse_args().data)
