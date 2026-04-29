"""Facebook Prophet — weekly observations, yearly seasonality."""

from __future__ import annotations

import numpy as np
import pandas as pd
from prophet import Prophet


def fit_prophet(train_df: pd.DataFrame) -> Prophet:
    p_train = train_df.rename(columns={"week_start": "ds", "y": "y"}).copy()
    m = Prophet(
        weekly_seasonality=False,
        daily_seasonality=False,
        yearly_seasonality=True,
        seasonality_mode="multiplicative",
    )
    m.fit(p_train[["ds", "y"]])
    return m


def prophet_val_predict(model: Prophet, val_dates: pd.Series) -> np.ndarray:
    future_val = pd.DataFrame({"ds": pd.to_datetime(val_dates)})
    return model.predict(future_val)["yhat"].values.astype(float)


def prophet_future_forecast(full_df: pd.DataFrame, horizon: int) -> tuple[Prophet, pd.DataFrame]:
    """Refit on full series; return model and forecast frame for next `horizon` Mondays."""
    p_full = full_df.rename(columns={"week_start": "ds", "y": "y"}).copy()
    m = Prophet(
        weekly_seasonality=False,
        daily_seasonality=False,
        yearly_seasonality=True,
        seasonality_mode="multiplicative",
    )
    m.fit(p_full[["ds", "y"]])
    last_ds = p_full["ds"].max()
    freq = pd.date_range(last_ds + pd.Timedelta(weeks=1), periods=horizon, freq="W-MON")
    fut = pd.DataFrame({"ds": freq})
    fc = m.predict(fut)
    out = pd.DataFrame({"ds": freq, "yhat": fc["yhat"].values})
    return m, out
