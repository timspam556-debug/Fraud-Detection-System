"""Log completed, reproducible experiments to a local MLflow store."""
import argparse
import json
from pathlib import Path

def log(uri="sqlite:///mlflow.db"):
    import mlflow
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("fraud-chronological")
    for filename in ("real.json","tuned.json"):
        report=json.loads((Path("results")/filename).read_text())
        runs=report.get("models",{"tuned":report})
        for name,record in runs.items():
            with mlflow.start_run(run_name=name):
                mlflow.log_param("source",filename)
                mlflow.log_param("threshold",record["threshold"])
                for split in ("validation","test"):
                    for key,value in record.get(split,{}).items():
                        if isinstance(value,(int,float)): mlflow.log_metric(f"{split}_{key}",value)
                mlflow.log_artifact(str(Path("results")/filename))
                if name=="tuned": mlflow.log_artifact("artifacts/model.joblib",artifact_path="model")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--uri",default="sqlite:///mlflow.db");log(p.parse_args().uri)
