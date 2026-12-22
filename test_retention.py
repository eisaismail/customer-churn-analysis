import unittest

import numpy as np
import pandas as pd

from retention import capacity_metrics, evaluate


class CapacityMetricTests(unittest.TestCase):
    def test_ties_are_reproducible(self):
        y = np.array([1, 0] * 10)
        score = np.ones(20)
        self.assertEqual(
            capacity_metrics(y, score, budgets=(25,)),
            capacity_metrics(y, score, budgets=(25,)),
        )

    def test_rejects_misaligned_inputs(self):
        with self.assertRaisesRegex(ValueError, "aligned"):
            capacity_metrics([0, 1], [0.2])


class PublishedDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = pd.read_csv("Telco-Customer-Churn.csv")

    def test_published_review_counts_are_reproducible(self):
        rows = evaluate(self.data)
        self.assertEqual(
            [(r["budget_pct"], r["reviewed"], r["recorded_churn"]) for r in rows],
            [(5, 352, 284), (10, 704, 533), (20, 1408, 905)],
        )

    def test_duplicate_customer_ids_are_rejected(self):
        duplicate = self.data.iloc[:10].copy()
        duplicate.loc[duplicate.index[1], "customerID"] = duplicate.iloc[0].customerID
        with self.assertRaisesRegex(ValueError, "one record per customer"):
            evaluate(duplicate)

    def test_customer_id_is_not_a_predictor(self):
        renamed = self.data.copy()
        renamed["customerID"] = [f"masked-{i}" for i in range(len(renamed))]
        self.assertEqual(evaluate(self.data), evaluate(renamed))


if __name__ == "__main__":
    unittest.main()
