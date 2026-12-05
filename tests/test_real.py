import unittest
import numpy as np
from fraud.real import threshold_on_validation
from fraud.train import cost

class RealTests(unittest.TestCase):
    def test_threshold_matches_brute_force(self):
        rng=np.random.default_rng(42)
        for _ in range(20):
            y=rng.integers(0,2,30)
            p=rng.integers(0,10,30)/10
            t=threshold_on_validation(y,p)
            self.assertEqual(cost(y,p,t),min(cost(y,p,v) for v in [*p,2.]))
