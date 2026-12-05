"""Global SHAP importance on the development period only."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from catboost import Pool
from fraud.real import COLS

def run():
    artifact=joblib.load("artifacts/model.joblib")
    model=artifact["model"]
    if not hasattr(model,"get_feature_importance"):
        raise ValueError("SHAP export currently supports CatBoost artifacts")
    df=pd.read_csv("data/creditcard.csv").sort_values("Time",kind="stable")
    sample=df.iloc[:int(.6*len(df))].sample(n=1000,random_state=42)[COLS]
    values=model.get_feature_importance(Pool(sample),type="ShapValues",thread_count=2)
    raw=model.predict(sample,prediction_type="RawFormulaVal")
    np.testing.assert_allclose(values.sum(axis=1),raw,rtol=1e-6,atol=1e-6)
    scores=dict(zip(COLS,np.abs(values[:,:-1]).mean(axis=0).tolist()))
    Path("results/shap.json").write_text(json.dumps({"sample_size":len(sample),"units":"raw logit","mean_abs_shap":dict(sorted(scores.items(),key=lambda item:-item[1]))},indent=2)+"\n")

if __name__=="__main__": run()
