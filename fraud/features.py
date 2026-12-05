"""Point-in-time features: update history only after scoring each transaction."""
from collections import defaultdict, deque
import math
import pandas as pd

FEATURES = ["log_amount","foreign","online","hour_sin","hour_cos","prior_count",
            "amount_ratio","seconds_since_last","count_1h","merchant_prior_count"]

class FeatureState:
    def __init__(self):
        self.users = defaultdict(lambda: [0,0.,None,deque()])
        self.merchants = defaultdict(int)
        self.last_timestamp = None

    def transform_one(self, row):
        t, u, m, a = int(row["timestamp"]), int(row["user"]), int(row["merchant"]), float(row["amount"])
        if not math.isfinite(a) or a <= 0 or (self.last_timestamp is not None and t < self.last_timestamp):
            raise ValueError("invalid amount or out-of-order transaction")
        count, total, last, recent = self.users[u]
        while recent and recent[0] <= t-3600:
            recent.popleft()
        hour = (t % 86400)/86400 * 2*math.pi
        result = [math.log1p(a), row["foreign"], row["online"], math.sin(hour),math.cos(hour),count,
                  a/(total/count) if count else 1., min(t-last,86400) if last is not None else 86400,
                  len(recent), self.merchants[m]]
        recent.append(t)
        self.users[u] = [count+1,total+a,t,recent]
        self.merchants[m] += 1
        self.last_timestamp = t
        return result

def transform(frame):
    state = FeatureState()
    return pd.DataFrame([state.transform_one(row) for row in frame.to_dict("records")],columns=FEATURES)
