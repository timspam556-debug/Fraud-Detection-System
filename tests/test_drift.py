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
    def test_invalid_samples(self):
        for sample in ([], [np.nan], [np.inf], [[1, 2]]):
            with self.subTest(sample=sample):
                with self.assertRaises(ValueError):
                    psi(sample, [1, 2])
                with self.assertRaises(ValueError):
                    psi([1, 2], sample)
    def test_invalid_bins(self):
        for bins in (0, 1, -2, True, 2.5):
            with self.subTest(bins=bins), self.assertRaises(ValueError):
                psi([1, 2], [1, 2], bins=bins)
