# Contributing

1. Use Python 3.12 and install `requirements.txt` inside a virtual environment.
2. Create a branch for focused changes; add tests for bug fixes.
3. Run `python -m unittest discover -s tests` and `python -m fraud.train`.
4. For ML changes, preserve chronological splits and select parameters and thresholds only on development data. Report seeds, dataset fingerprints, limitations and aggregate results.
5. Do not commit datasets, model weights, credentials, MLflow databases, or raw transaction records.
6. Open a pull request explaining the change, its validation and risks.

The container smoke test uses a synthetic fixture; it does not need the real dataset.
