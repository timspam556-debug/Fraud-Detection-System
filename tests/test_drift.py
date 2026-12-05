import unittest
import numpy as np
from fraud.drift import psi
class DriftTests(unittest.TestCase):
    def test_unchanged(self):
        x=np.arange(100)
        self.assertAlmostEqual(psi(x,x),0)
    def test_shift(self):
        x=np.arange(100)
        self.assertGreater(psi(x,x+1000),.25)
    def test_constant_reference(self):
        x=np.ones(100)
        self.assertAlmostEqual(psi(x,x),0)
        self.assertGreater(psi(x,x+1),.25)
        self.assertGreater(psi(x,x-1),.25)
