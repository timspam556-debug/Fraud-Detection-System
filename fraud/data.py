"""Deterministic synthetic transaction stream with a late distribution shift."""
import numpy as np
import pandas as pd

def generate(n=30000, seed=42):
    rng = np.random.default_rng(seed)
    users = rng.integers(0, 800, n)
    merchant = rng.integers(0, 150, n)
    timestamp = np.cumsum(rng.integers(1, 60, n))
    typical = rng.lognormal(3.5, .7, 800)
    amount = typical[users] * rng.lognormal(0, .6, n)
    foreign = rng.binomial(1, .08, n)
    online = rng.binomial(1, .45, n)
    risk = -5.4 + 1.4*foreign + .8*online + .7*(merchant % 19 == 0)
    risk += .8 * (np.arange(n) >= int(.75*n))
    fraud = rng.random(n) < 1/(1+np.exp(-risk))
    amount *= np.where(fraud, rng.lognormal(.95,.8,n), 1)
    return pd.DataFrame(dict(timestamp=timestamp,user=users,merchant=merchant,
                             amount=amount,foreign=foreign,online=online,fraud=fraud.astype(int)))
