"""Population stability index with fixed reference quantile bins."""
import json
import numpy as np
import pandas as pd
from fraud.real import load_transactions, chronological_boundaries, COLS

def psi(reference, current, bins=10):
    if isinstance(bins, bool) or not isinstance(bins, (int, np.integer)) or bins < 2:
        raise ValueError("bins must be an integer >= 2")
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    for name, values in (("reference", reference), ("current", current)):
        if values.ndim != 1 or not values.size or not np.isfinite(values).all():
            raise ValueError(f"{name} must be a non-empty finite 1-D sample")
    edges=np.unique(np.quantile(reference,np.linspace(0,1,bins+1)))
    if len(edges)<2: edges=np.array([-np.inf, edges[0], np.nextafter(edges[0], np.inf), np.inf])
    else: edges=np.r_[-np.inf,edges[1:-1],np.inf]
    a=np.histogram(reference,bins=edges)[0]+.5
    b=np.histogram(current,bins=edges)[0]+.5
    a=a/a.sum(); b=b/b.sum()
    return float(np.sum((b-a)*np.log(b/a)))

def report(path):
    df=load_transactions(path)
    n=len(df); cuts=chronological_boundaries(df,(.6,.7,.8,.9),require_classes=False)
    reference=df.iloc[:cuts[0]]
    windows=[]
    for start,end,left,right in zip((.6,.7,.8,.9),(.7,.8,.9,1.),cuts,cuts[1:]+[n]):
        current=df.iloc[left:right]
        scores={col:psi(reference[col],current[col]) for col in COLS}
        windows.append({"start_fraction":start,"end_fraction":end,"prevalence":float(current.Class.mean()),
                        "psi":scores,"flagged":[k for k,v in scores.items() if v>=.25]})
    return {"reference_prevalence":float(reference.Class.mean()),"windows":windows,"heuristic_alert_threshold":.25}

if __name__=="__main__":
    from pathlib import Path
    Path("results/drift.json").write_text(json.dumps(report("data/creditcard.csv"),indent=2)+"\n")
