"""Offline checks for splits, forecast origins and error units."""

import io

import numpy as np
import pandas as pd
import pytest

from ml_portfolio import forecast


def monthly(n=156):
    dates = pd.date_range("2001-01-01", periods=n, freq="MS")
    rng = np.random.default_rng(42)
    return pd.Series(100 + rng.normal(size=n), index=dates)


def test_seasonal_forecast_uses_only_last_year_of_training():
    train = monthly()
    seasonal, ar = forecast.predict(train)
    np.testing.assert_array_equal(seasonal, train.iloc[-12:])
    assert ar.shape == (12,)
    assert np.isfinite(ar).all()


def test_expanding_history_never_contains_the_period_being_scored(monkeypatch):
    series = monthly()
    observed = []

    def spy(history):
        observed.append(history.copy())
        return np.ones(12), np.ones(12)

    monkeypatch.setattr(forecast, "predict", spy)
    rows = forecast.backtest(series, windows=3)
    assert [r["train_months"] for r in rows] == [120, 132, 144]
    for i, history in enumerate(observed):
        pd.testing.assert_series_equal(history, series.iloc[: 120 + 12 * i])
        assert history.index[-1] < pd.Timestamp(rows[i]["start"])
    assert rows[-1]["end"] == "2013-12"


def test_changing_future_values_cannot_change_an_earlier_report():
    series = monthly()
    changed = series.copy()
    changed.iloc[-12:] *= 2
    before = forecast.backtest(series, windows=2)
    after = forecast.backtest(changed, windows=2)
    assert before[0] == after[0]
    assert before[1] != after[1]


def test_mape_in_percent_and_sign_of_error_gap(monkeypatch):
    series = monthly()
    series.iloc[-12:] = 100
    monkeypatch.setattr(
        forecast, "predict", lambda _: (np.full(12, 115), np.array([95] * 8 + [120] * 4))
    )
    row = forecast.backtest(series, windows=1)[0]
    assert row["seasonal_mape_pct"] == 15
    assert row["ar48_mape_pct"] == 10
    assert row["months_ar_better"] == 8
    assert row["monthly_gap_pp"] == [10] * 8 + [-5] * 4


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, np.inf])
def test_bad_values_are_not_silently_scored(bad):
    series = monthly()
    series.iloc[12] = bad
    with pytest.raises(ValueError, match="positive"):
        forecast.backtest(series)


def test_missing_month_is_rejected():
    with pytest.raises(ValueError, match="consecutive"):
        forecast.backtest(monthly().drop("2002-03-01"))


def test_too_little_history_is_rejected_before_fitting():
    with pytest.raises(ValueError, match="Insufficient"):
        forecast.backtest(monthly(109), windows=1)


def test_changed_data_is_rejected(monkeypatch):
    monkeypatch.setattr(forecast, "urlopen", lambda *a, **k: io.BytesIO(b"unexpected"))
    with pytest.raises(ValueError, match="Unexpected H02"):
        forecast.load_h02()
