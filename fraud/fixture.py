"""Generate a synthetic artifact for infrastructure smoke tests only."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from fraud.real import COLS

def build(path):
    rng = np.random.default_rng(42)
    x = pd.DataFrame(rng.normal(size=(200, len(COLS))), columns=COLS)
    y = (x.V1 + x.V2 > 1).astype(int)
    model = LogisticRegression().fit(x, y)
    p = np.clip(model.predict_proba(x)[:, 1], 1e-7, 1-1e-7)
    calibrator = LogisticRegression().fit(np.log(p/(1-p)).reshape(-1,1), y)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(model=model, calibrator=calibrator, threshold=.5, columns=COLS), path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/ci-model.joblib")
    build(parser.parse_args().output)
