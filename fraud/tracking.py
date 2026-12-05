"""Log completed, reproducible experiments to a local MLflow store."""
import argparse
import json
import joblib
from fraud.real import dataset_sha256
from pathlib import Path

def log(uri="sqlite:///mlflow.db"):
    import mlflow
    tuned = json.loads(Path("results/tuned.json").read_text())
    artifact = joblib.load("artifacts/model.joblib")
    if (tuned.get("dataset_sha256") != artifact.get("dataset_sha256")
            or tuned["threshold"] != artifact["threshold"]
            or tuned.get("artifact_sha256") != dataset_sha256("artifacts/model.joblib")):
        raise ValueError("model artifact and tuning report do not match")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("fraud-chronological")
    for filename in ("real.json","tuned.json"):
        report=json.loads((Path("results")/filename).read_text())
        runs=report.get("models",{"tuned":report})
        for name,record in runs.items():
            with mlflow.start_run(run_name=name):
                mlflow.log_param("source",filename)
                mlflow.log_param("threshold",record["threshold"])
                mlflow.log_param("dataset_sha256",report.get("dataset_sha256",report.get("sha256","unknown")))
                if name=="tuned":
                    mlflow.log_param("selected",record["selected"])
                    mlflow.log_metric("raw_brier",record["raw_brier"])
                    mlflow.log_metric("calibrated_brier",record["calibrated_brier"])
                for split in ("validation","test"):
                    for key,value in record.get(split,{}).items():
                        if isinstance(value,(int,float)): mlflow.log_metric(f"{split}_{key}",value)
                mlflow.log_artifact(str(Path("results")/filename))
                if name=="tuned": mlflow.log_artifact("artifacts/model.joblib",artifact_path="model")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--uri",default="sqlite:///mlflow.db");log(p.parse_args().uri)
