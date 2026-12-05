# Local risk-scoring API

Start after training with `python -m fraud.tune`, then run `python -m fraud.api`. Default address: `127.0.0.1:8080`. Do not expose this unauthenticated development service to the internet.

## GET /health

```sh
curl -s http://127.0.0.1:8080/health
```

```json
{"healthy": true}
```

## POST /score

The JSON object must contain exactly 30 numeric keys: `Time`, `Amount`, and `V1` through `V28`. Time and Amount must be nonnegative. All values must be finite and have magnitude at most 1e12. These features follow the ULB dataset schema; arbitrary zeros are only suitable as a smoke-test input.

```sh
python -c 'import json; print(json.dumps(dict.fromkeys(["Time", "Amount"] + [f"V{i}" for i in range(1,29)], 0)))' > transaction.json
curl -s -H 'Content-Type: application/json' -d @transaction.json http://127.0.0.1:8080/score
```

Example response shape (illustrative probabilities):

```json
{"risk": 0.002, "flag": false, "threshold": 0.03631533412412522}
```

- `risk`: calibrated model score in [0, 1], not a guaranteed fraud probability.
- `flag`: true if risk is at least threshold.
- `threshold`: validation-selected cost-sensitive decision cutoff.

| Status | Meaning |
|---|---|
| 200 | Successful scoring or health check |
| 400 | Invalid JSON, duplicate keys, invalid schema or request size |
| 404 | Unknown route |
| 408 | Request read timeout |

The request body is limited to 16 KiB. Only load locally trained trusted joblib files. This API is a single-process demo without authentication, TLS, rate limiting or production availability guarantees.
