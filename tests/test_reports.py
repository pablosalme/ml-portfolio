"""Consistency checks on the two small reports available without retraining."""

import json
from pathlib import Path
from statistics import mean

import numpy as np
import pytest

RESULTS = Path(__file__).parents[1] / "results"


def test_saved_periods_and_monthly_gaps():
    reports = json.loads((RESULTS / "h02.json").read_text())
    assert len(reports) == 5
    assert reports[-1]["train_months"] == 183
    assert reports[-1]["end"] == "2008-06"
    for row in reports:
        gaps = row["monthly_gap_pp"]
        assert len(gaps) == 12
        assert sum(d > 0 for d in gaps) == row["months_ar_better"]
        assert mean(gaps) == pytest.approx(
            row["seasonal_mape_pct"] - row["ar48_mape_pct"], abs=2e-6
        )


def test_saved_mnist_metrics_match_the_confusion_matrices():
    report = json.loads((RESULTS / "mnist.json").read_text())
    assert report["training"] + report["validation"] == 60_000
    assert report["test"] == 10_000
    for model in report["models"].values():
        counts = np.asarray(model["confusion_matrix"])
        assert counts.shape == (10, 10)
        assert counts.sum() == report["test"]
        assert counts.sum() - counts.trace() == model["errors"]
        assert counts.trace() / counts.sum() == pytest.approx(model["accuracy"])
        f1 = 2 * counts.diagonal() / (counts.sum(axis=0) + counts.sum(axis=1))
        assert f1.mean() == pytest.approx(model["macro_f1"])
