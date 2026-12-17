import unittest
import tempfile
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from fraud.real import COLS
from fraud.inference import Scorer

class InferenceTests(unittest.TestCase):
    def test_artifact_and_schema(self):
        x=pd.DataFrame(np.array([[0]*30,[1]*30,[2]*30,[3]*30]),columns=COLS)
        y=[0,0,1,1]
        model=LogisticRegression().fit(x,y)
        calibrator=LogisticRegression().fit(np.array([[-2],[-1],[1],[2]]),y)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"model.joblib"
            joblib.dump(dict(model=model,calibrator=calibrator,threshold=.5,columns=COLS),path)
            scorer=Scorer(path)
            self.assertLess(scorer.predict(dict.fromkeys(COLS,0))["risk"],scorer.predict(dict.fromkeys(COLS,3))["risk"])
            joblib.dump(dict(model=model,calibrator=None,threshold=.5,columns=COLS),path)
            raw_scorer=Scorer(path)
            raw_score=raw_scorer.predict(dict.fromkeys(COLS,0))
            self.assertAlmostEqual(raw_score["risk"],float(model.predict_proba(pd.DataFrame([[0]*30],columns=COLS))[0,1]))
            for row in ({},dict.fromkeys(COLS,float("nan")),dict.fromkeys(COLS,-1)):
                with self.assertRaises(ValueError): scorer.predict(row)
