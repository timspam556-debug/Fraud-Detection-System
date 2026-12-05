"""Exploratory held-out ablations and time-block bootstrap."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, recall_score
from fraud.real import load_transactions, chronological_boundaries, dataset_sha256, COLS, metrics, threshold_on_validation
from fraud.train import cost

def bootstrap(y,p,t,blocks=100,repeats=500):
    rng=np.random.default_rng(42)
    groups=np.array_split(np.arange(len(y)),blocks)
    samples=[]
    for _ in range(repeats):
        ids=np.concatenate([groups[i] for i in rng.integers(blocks,size=blocks)])
        if y[ids].sum()==0: continue
        samples.append([average_precision_score(y[ids],p[ids]),recall_score(y[ids],p[ids]>=t),cost(y[ids],p[ids],t)])
    return dict(zip(("average_precision","recall","cost"),np.quantile(samples,[.025,.975],axis=0).T.tolist()))

def run():
    df=load_transactions("data/creditcard.csv")
    times=df.Time.to_numpy(); y=df.Class.to_numpy()
    a,b,c=chronological_boundaries(df,(.6,.7,.8))
    artifact=joblib.load("artifacts/model.joblib")
    if artifact.get("dataset_sha256") != dataset_sha256("data/creditcard.csv"):
        raise ValueError("dataset does not match model provenance")
    m=artifact["model"]; calibrator=artifact["calibrator"]
    raw=m.predict_proba(df[COLS].iloc[c:])[:,1]
    p=np.clip(raw,1e-7,1-1e-7)
    p=calibrator.predict_proba(np.log(p/(1-p)).reshape(-1,1))[:,1]
    report={"bootstrap":{"method":"100 contiguous blocks sampled with replacement","repeats":500,
                         "intervals":bootstrap(y[c:],p,artifact["threshold"])}, "ablation":{}}
    for name,cols in [("all",COLS),("without_time",COLS[1:]),("without_amount",COLS[:-1]),("pca_only",COLS[1:-1])]:
        model=CatBoostClassifier(iterations=250,depth=4,verbose=False,thread_count=2,random_seed=42,allow_writing_files=False)
        model.fit(df[cols].iloc[:a],y[:a])
        val=model.predict_proba(df[cols].iloc[b:c])[:,1]; t=threshold_on_validation(y[b:c],val)
        q=model.predict_proba(df[cols].iloc[c:])[:,1]
        report["ablation"][name]=metrics(y[c:],q,t)
        print(name,report["ablation"][name],flush=True)
    Path("results/analysis.json").write_text(json.dumps(report,indent=2)+"\n")
if __name__=="__main__": run()
