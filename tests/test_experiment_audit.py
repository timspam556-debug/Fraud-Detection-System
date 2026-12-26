import unittest
from pathlib import Path
from fraud.experiment_audit import audit, checked_row


class AuditTests(unittest.TestCase):
    def test_published_reports(self):
        report = audit(Path(__file__).resolve().parents[1] / "results")
        rows = {(r["run"],r["model"]):r["cost"] for r in report["rows"]}
        self.assertEqual(rows["fixed-60-20-20","catboost"], 190)
        self.assertEqual(rows["tuned-eight","cat_4"], 202)
        self.assertEqual(rows["expanded-fourteen","cat_4_500"], 235)
        self.assertEqual(report["fixed_selected_by_validation"], "logistic_balanced")

    def test_reject_inconsistent_cost(self):
        metrics = dict(confusion=[[4,1],[1,1]],precision=.5,recall=.5,
                       alerts=2,cost=12,average_precision=.5)
        with self.assertRaises(ValueError):
            checked_row(metrics,.5,dict(size=7,positives=2))
