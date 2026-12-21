"""Recalculate the headline numbers from the published reports with Python alone."""

import json
import unittest
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).parents[1] / "results"


class PublishedResults(unittest.TestCase):
    def test_ar48_wins_two_of_five_years(self):
        periods = json.loads((RESULTS / "h02.json").read_text(encoding="utf-8"))
        self.assertEqual(len(periods), 5)
        for i, row in enumerate(periods):
            with self.subTest(start=row["start"]):
                self.assertEqual(row["train_months"], 135 + 12 * i)
                self.assertEqual(row["start"], f"{2003 + i}-07")
                self.assertEqual(row["end"], f"{2004 + i}-06")
                gaps = row["monthly_gap_pp"]
                self.assertEqual(len(gaps), 12)
                self.assertEqual(sum(d > 0 for d in gaps), row["months_ar_better"])
                # Both the monthly differences and the annual scores are rounded.
                self.assertAlmostEqual(
                    mean(gaps), row["seasonal_mape_pct"] - row["ar48_mape_pct"], delta=2e-6
                )
        self.assertEqual(sum(mean(p["monthly_gap_pp"]) > 0 for p in periods), 2)

    def test_convolutional_network_makes_173_fewer_errors(self):
        report = json.loads((RESULTS / "mnist.json").read_text(encoding="utf-8"))
        self.assertEqual(report["training"] + report["validation"], 60_000)
        self.assertEqual(report["test"], 10_000)
        errors = {}
        for name, model in report["models"].items():
            counts = model["confusion_matrix"]
            self.assertEqual(len(counts), 10)
            self.assertTrue(all(len(row) == 10 for row in counts))
            self.assertTrue(all(isinstance(n, int) and n >= 0 for row in counts for n in row))
            self.assertEqual(sum(map(sum, counts)), report["test"])

            correct = sum(row[digit] for digit, row in enumerate(counts))
            errors[name] = report["test"] - correct
            self.assertEqual(errors[name], model["errors"])
            self.assertAlmostEqual(correct / report["test"], model["accuracy"])
            # For each digit, F1 = 2 * true positives / (actual + predicted).
            f1 = []
            for digit, row in enumerate(counts):
                predicted = sum(other[digit] for other in counts)
                f1.append(2 * row[digit] / (sum(row) + predicted))
            self.assertAlmostEqual(mean(f1), model["macro_f1"])
        self.assertEqual(errors["dense"] - errors["convolutional"], 173)
