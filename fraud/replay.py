"""Chronological replay, with delayed labels used only for offline evaluation."""
import argparse
import json
import time
from pathlib import Path
import pandas as pd
import numpy as np
from fraud.real import load_transactions, chronological_boundaries, dataset_sha256, COLS, metrics
from fraud.inference import Scorer

def replay(path, limit=5000, window=500):
    if limit<=0 or window<=0: raise ValueError("positive limit and window required")
    df=load_transactions(path)
    times=df.Time.to_numpy()
    start,=chronological_boundaries(df,(.8,),require_classes=False)
    df=df.iloc[start:start+limit]
    scorer=Scorer()
    if scorer.dataset_sha256 != dataset_sha256(path):
        raise ValueError("dataset does not match model provenance")
    predictions=[]; latencies=[]; windows=[]
    for i,row in enumerate(df.to_dict("records")):
        begin=time.perf_counter()
        result=scorer.predict({k:row[k] for k in COLS})
        latencies.append((time.perf_counter()-begin)*1000)
        predictions.append(result["risk"])
        if (i+1)%window==0 or i+1==len(df):
            block=np.array(predictions[-((i%window)+1):])
            windows.append({"end":i+1,"alerts":int((block>=scorer.threshold).sum()),"mean_risk":float(block.mean())})
    return {"count":len(df),"threshold":scorer.threshold,"p50_ms":float(np.median(latencies)),
            "p95_ms":float(np.quantile(latencies,.95)), "windows":windows,
            "positive_labels":int(df.Class.sum()),"offline_metrics":metrics(df.Class.to_numpy(),np.array(predictions),scorer.threshold) if df.Class.nunique()==2 else None}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",default="data/creditcard.csv");p.add_argument("--limit",type=int,default=5000);p.add_argument("--window",type=int,default=500)
    a=p.parse_args(); result=replay(a.data,a.limit,a.window)
    Path("results/replay.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
