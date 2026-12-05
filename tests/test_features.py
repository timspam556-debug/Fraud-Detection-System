import unittest
import numpy as np
from fraud.data import generate
from fraud.features import transform, FeatureState
from fraud.train import cost

class Tests(unittest.TestCase):
    def test_prefix_invariance(self):
        d=generate(100)
        np.testing.assert_allclose(transform(d.iloc[:30]),transform(d).iloc[:30])
    def test_no_label_leakage(self):
        d=generate(100)
        np.testing.assert_allclose(transform(d),transform(d.assign(fraud=1-d.fraud)))
    def test_history(self):
        state=FeatureState()
        row=dict(timestamp=1,user=1,merchant=1,amount=10,foreign=0,online=1)
        self.assertEqual(state.transform_one(row)[5],0)
        row.update(timestamp=2,amount=20)
        self.assertEqual(state.transform_one(row)[5:9],[1,2,1,1])
        row.update(timestamp=1)
        with self.assertRaises(ValueError): state.transform_one(row)
    def test_cost(self):
        self.assertEqual(cost(np.array([1,0]),np.array([.1,.9]),.5),11)
