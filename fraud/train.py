"""Chronological train/validation/test evaluation with validation-only threshold tuning."""
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, confusion_matrix
from fraud.data import generate
from fraud.features import transform

def cost(y, p, threshold):
    pred = p >= threshold
    return float(10*np.sum((y==1)&~pred) + np.sum((y==0)&pred))

def evaluate(y,p,threshold):
    pred=p>=threshold
    return dict(average_precision=float(average_precision_score(y,p)),roc_auc=float(roc_auc_score(y,p)),
                precision=float(precision_score(y,pred,zero_division=0)),recall=float(recall_score(y,pred,zero_division=0)),
                cost=cost(y,p,threshold),confusion=confusion_matrix(y,pred,labels=[0,1]).tolist())

def run(n=30000):
    df=generate(n)
    x=transform(df); y=df.fraud.to_numpy()
    a,b=int(.6*n),int(.8*n)
    models={"logistic":make_pipeline(StandardScaler(),LogisticRegression(max_iter=500)),
            "hist_gradient_boosting":HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,random_state=42,early_stopping=False)}
    report={"data":"synthetic","split_sizes":[a,b-a,n-b],"test_prevalence":float(y[b:].mean()),
            "cost_assumption":{"false_negative":10,"false_positive":1},"models":{}}
    for name,model in models.items():
        model.fit(x.iloc[:a],y[:a])
        val=model.predict_proba(x.iloc[a:b])[:,1]
        thresholds=np.r_[0,np.unique(val),np.nextafter(1.,2.)]
        threshold=float(min(thresholds,key=lambda t:cost(y[a:b],val,t)))
        test=model.predict_proba(x.iloc[b:])[:,1]
        report["models"][name]={"threshold":threshold,"validation":evaluate(y[a:b],val,threshold),"test":evaluate(y[b:],test,threshold)}
    report["never_flag_cost"]=float(10*y[b:].sum())
    return report

if __name__=="__main__":
    result=run()
    Path("results").mkdir(exist_ok=True)
    Path("results/baseline.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
