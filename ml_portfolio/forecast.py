"""Reproduce the H02 exercise and check how sensitive it is to the forecast origin."""

import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_percentage_error
from statsmodels.tsa.ar_model import AutoReg

H02_URL = (
    "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/"
    "cc03c29690889dbe83089f5206e2422db8c3f71f/csv/fpp2/h02.csv"
)
H02_SHA256 = "ab8c1d6a19af5aeb210b6e7fc42df3e03be1676c684a9f5cb8860d3e8e164cc6"
HORIZON = 12
LAGS = 48


def load_h02() -> pd.Series:
    """Get public Medicare Australia observations and match the original date range."""
    with urlopen(H02_URL, timeout=30) as response:
        payload = response.read()
    if hashlib.sha256(payload).hexdigest() != H02_SHA256:
        raise ValueError("Unexpected H02 data. Check the upstream CSV before using it.")

    frame = pd.read_csv(io.BytesIO(payload))
    # R's monthly ts index encodes July 1991 as 1991 + 6/12.
    dates = pd.date_range("1991-07-01", "2008-06-01", freq="MS")
    if len(frame) != len(dates) or not np.allclose(
        frame["time"], dates.year + (dates.month - 1) / 12, rtol=0, atol=1e-8
    ):
        raise ValueError("Expected 204 monthly values in chronological order.")

    series = pd.Series(frame["value"].to_numpy(), index=dates, name="expenditure")
    return series.loc["1992-04":]


def predict(history: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Forecast 12 months without exposing either model to future observations."""
    values = history.to_numpy(dtype=float)
    if len(values) <= 2 * LAGS + 1:
        raise ValueError("Insufficient history for a model with 48 lags and an intercept.")
    baseline = values[-HORIZON:].copy()
    model = AutoReg(values, lags=LAGS, trend="c").fit()
    # Beyond step 1, missing lagged inputs come from earlier forecasts.
    return baseline, model.forecast(steps=HORIZON)


def backtest(series: pd.Series, windows: int = 5) -> list[dict]:
    """Use expanding training histories followed by non-overlapping 12-month tests."""
    if windows < 1 or len(series) <= windows * HORIZON:
        raise ValueError("Choose a positive number of windows and leave room for training.")
    months = pd.date_range(series.index[0], periods=len(series), freq="MS")
    if not series.index.equals(months):
        raise ValueError("Expected consecutive month starts in chronological order.")
    if not np.isfinite(series).all() or (series <= 0).any():
        raise ValueError("This MAPE comparison requires finite, positive expenditure.")

    reports = []
    for position in range(len(series) - windows * HORIZON, len(series), HORIZON):
        train = series.iloc[:position]
        test = series.iloc[position : position + HORIZON]
        naive, ar = predict(train)
        actual = test.to_numpy()
        naive_mape = 100 * mean_absolute_percentage_error(actual, naive)
        ar_mape = 100 * mean_absolute_percentage_error(actual, ar)
        # Positive gaps favour AR. These are percentage points, not relative changes.
        gap = 100 * (np.abs(actual - naive) - np.abs(actual - ar)) / actual
        reports.append(
            {
                "train_months": len(train),
                "start": test.index[0].strftime("%Y-%m"),
                "end": test.index[-1].strftime("%Y-%m"),
                "seasonal_mape_pct": round(float(naive_mape), 6),
                "ar48_mape_pct": round(float(ar_mape), 6),
                "months_ar_better": int((gap > 0).sum()),
                "monthly_gap_pp": [round(float(value), 6) for value in gap],
            }
        )
    return reports


if __name__ == "__main__":
    reports = backtest(load_h02())
    destination = Path("results/h02.json")
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
    print("Period              Seasonal MAPE     AR(48) MAPE")
    for row in reports:
        print(
            f"{row['start']} to {row['end']}  "
            f"{row['seasonal_mape_pct']:10.2f}%  {row['ar48_mape_pct']:13.2f}%"
        )
