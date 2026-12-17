"""Load only a locally trained, trusted joblib artifact."""
import math
import joblib
import numpy as np
import pandas as pd
from fraud.real import COLS

class Scorer:
    def __init__(self,path="artifacts/model.joblib"):
        artifact=joblib.load(path)
        self.model=artifact["model"]; self.calibrator=artifact["calibrator"]
        self.threshold=artifact["threshold"]; self.columns=artifact["columns"]
        if list(self.columns) != COLS or not 0 <= self.threshold <= np.nextafter(1.,2.):
            raise ValueError("invalid artifact schema or threshold")
        self.dataset_sha256 = artifact.get("dataset_sha256")

    def predict(self, row):
        if not isinstance(row,dict) or set(row)!=set(self.columns):
            raise ValueError("incorrect feature schema")
        if not all(type(v) in (int,float) and abs(v)<=1e12 and math.isfinite(v) for v in row.values()):
            raise ValueError("features must be finite numbers")
        if row["Amount"]<0 or row["Time"]<0: raise ValueError("negative time or amount")
        x=pd.DataFrame([[row[c] for c in self.columns]],columns=self.columns)
        p=np.clip(self.model.predict_proba(x)[:,1],1e-7,1-1e-7)
        risk=float(p[0] if self.calibrator is None else self.calibrator.predict_proba(np.log(p/(1-p)).reshape(-1,1))[0,1])
        if not math.isfinite(risk) or not 0 <= risk <= 1:
            raise RuntimeError("invalid model output")
        return {"risk":risk,"flag":risk>=self.threshold,"threshold":self.threshold}
