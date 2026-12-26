import unittest
from fraud.review_budget import review_budgets


class BudgetTests(unittest.TestCase):
    def test_capacity_ties_and_cost(self):
        r=review_budgets([0,1,2,3600,3601],[0,1,1,0,1],
                         [.9,.9,.2,.1,.4],.5,budgets=(1,2),ratios=(1,10))
        one=r["budgets"]["1"]
        self.assertEqual(one["maximum_reviews"],2)
        self.assertEqual(one["top_k"]["alerts"],2)
        self.assertEqual(one["top_k"]["tp"],1)
        self.assertEqual(one["top_k"]["fp"],1)
        self.assertEqual(one["top_k"]["costs"]["10"],21)
        self.assertEqual(one["threshold_capped"]["alerts"],1)
        self.assertEqual(one["threshold_capped"]["costs"]["10"],31)
        self.assertEqual(r["budgets"]["2"]["top_k"]["alerts"],4)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            review_budgets([0],[1],[float("nan")],.5)

    def test_invalid_capacity_and_threshold(self):
        for threshold in (float("nan"), float("inf"), "0.5"):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                review_budgets([0],[1],[.5],threshold)
        for capacity in (-1, 1.5, 1.0, True):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                review_budgets([0],[1],[.5],.5,budgets=(capacity,))
        for interval in (0,-1,float("nan"),float("inf"),True):
            with self.subTest(interval=interval), self.assertRaises(ValueError):
                review_budgets([0],[1],[.5],.5,interval_seconds=interval)
        result=review_budgets([0],[1],[.5],1.00001,budgets=(0,))
        self.assertEqual(result["uncapped_threshold"]["alerts"],0)
        self.assertEqual(result["budgets"]["0"]["top_k"]["alerts"],0)
