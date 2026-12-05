# Release audit

## Resolved findings

| Finding | Resolution |
| --- | --- |
| Inconsistent temporal boundaries in reporting | Shared stable sorting and timestamp-group boundaries |
| Dataset/model provenance not checked | SHA-256 on input data and serialized model; matching checks before replay, SHAP, bootstrap and tracking |
| Automatic random internal early stopping in histogram baselines | Disabled; baseline and synthetic reports regenerated |
| Average precision mislabeled as PR-AUC in synthetic report | Metric renamed to average_precision |
| JSON duplicate keys, deeply nested input and interrupted reads | Explicit rejection and timeout handling |
| Invalid serialized model schema or decision threshold | Startup validation |
| Constant-feature drift regression not tested | Added positive and negative shift checks |
| Unnecessary workflow permission | Explicit read-only repository contents permission |

## Residual limitations

- The two-day public dataset and repeatedly examined holdout cannot establish deployment performance.
- The model is not a production payment decision service; serving is local and unauthenticated.
- The bootstrap is conditional on the fitted model and chosen block construction.
- SHAP export supports CatBoost; the feature-ablation report uses a fixed CatBoost configuration.
- Replay latency is host-dependent and does not measure concurrent HTTP requests.
- The model is deliberately not committed. Retrain it using the original input data before running downstream scripts.
