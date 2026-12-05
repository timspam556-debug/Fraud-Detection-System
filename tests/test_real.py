import unittest
import numpy as np
import pandas as pd
from fraud.real import chronological_boundaries, load_transactions, COLS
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


    def test_timestamps_stay_together(self):
        df=pd.DataFrame({"Time":[0,1,2,2,2,3,4,5],"Class":[0,1,0,1,0,1,0,1]})
        self.assertEqual(chronological_boundaries(df,(.5,)),[2])
        with self.assertRaises(ValueError):
            chronological_boundaries(df.assign(Time=0),(.5,))

    def test_invalid_dataset(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"test.csv"
            frame=pd.DataFrame([dict.fromkeys(COLS+["Class"],0)])
            frame.assign(Amount=-1).to_csv(path,index=False)
            with self.assertRaises(ValueError):
                load_transactions(path)
