"""Offline look-ahead review-capacity simulation, not an online alert queue."""
from numbers import Integral, Real
import numpy as np


def summarize(y, selected, ratios):
    tp=int(np.sum(selected & (y==1)))
    fp=int(np.sum(selected & (y==0)))
    fn=int(np.sum(~selected & (y==1)))
    return dict(alerts=tp+fp,tp=tp,fp=fp,fn=fn,
                recall=tp/(tp+fn) if tp+fn else 0,
                costs={str(r):r*fn+fp for r in ratios})


def review_budgets(times, y, scores, threshold, budgets=(5,20,50),
                   interval_seconds=3600, ratios=(1,5,10,20)):
    times=np.asarray(times); y=np.asarray(y); scores=np.asarray(scores)
    if times.shape!=y.shape or scores.shape!=y.shape or y.ndim!=1:
        raise ValueError("one-dimensional aligned arrays required")
    if not isinstance(threshold, Real) or not np.isfinite(threshold):
        raise ValueError("threshold must be finite")
    if (not isinstance(interval_seconds, Real) or isinstance(interval_seconds, bool)
            or not np.isfinite(interval_seconds) or interval_seconds <= 0):
        raise ValueError("interval must be finite and positive")
    if any(not isinstance(k, Integral) or isinstance(k, bool) or k < 0 for k in budgets):
        raise ValueError("capacities must be nonnegative integers")
    if not np.isfinite(times).all() or not np.isfinite(scores).all() or not np.isin(y,[0,1]).all():
        raise ValueError("invalid review inputs")
    buckets=np.floor(times/interval_seconds)
    windows=[np.flatnonzero(buckets==b) for b in np.unique(buckets)]
    threshold_mask=scores>=threshold
    report=dict(interval_seconds=interval_seconds,intervals=len(windows),
                method="offline rankings within elapsed-time buckets; stable row order resolves score ties",
                cost_assumption="illustrative FN multiplier, FP=1",
                uncapped_threshold=summarize(y,threshold_mask,ratios),budgets={})
    for k in budgets:
        top=np.zeros(len(y),dtype=bool)
        capped=np.zeros(len(y),dtype=bool)
        for indices in windows:
            order=indices[np.argsort(-scores[indices],kind="stable")]
            top[order[:k]]=True
            capped[order[threshold_mask[order]][:k]]=True
        report["budgets"][str(k)]={
            "threshold_capped":summarize(y,capped,ratios),
            "top_k":summarize(y,top,ratios),
            "maximum_reviews":len(windows)*k,
        }
    return report


def compare_policy_costs(windows):
    """Select lowest descriptive total retrospective cost, not deployment policy."""
    totals={}
    for window in windows:
        for family, result in window["models"].items():
            for cap, policies in result["review_budgets"]["budgets"].items():
                for policy in ("threshold_capped","top_k"):
                    for ratio, value in policies[policy]["costs"].items():
                        candidates=totals.setdefault(cap,{}).setdefault(ratio,{})
                        key=f"{family}:{policy}"
                        candidates[key]=candidates.get(key,0)+value
    return {cap:{ratio:dict(costs=candidates,
                            minimum=[name for name,c in candidates.items() if c==min(candidates.values())])
                 for ratio,candidates in group.items()}
            for cap,group in totals.items()}
