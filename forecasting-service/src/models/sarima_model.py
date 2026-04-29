"""ARIMA / SARIMA via pmdarima.auto_arima with weekly seasonality."""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pandas as pd
from pmdarima import auto_arima

warnings.filterwarnings("ignore", category=FutureWarning)


def _make_auto_arima(y: np.ndarray, seasonal_period: int):
    seasonal = len(y) >= 2 * seasonal_period + 12
    m = seasonal_period if seasonal else 1
    return auto_arima(
        y,
        seasonal=seasonal,
        m=m,
        suppress_warnings=True,
        stepwise=True,
        max_p=4,
        max_q=4,
        max_P=2,
        max_Q=2,
        max_order=15,
        error_action="ignore",
        approximation=True,
        trace=False,
    )


def sarima_val_predict(train_y: pd.Series, val_len: int) -> tuple[object, np.ndarray]:
    """Fit on training series; forecast validation window."""
    y = train_y.astype(float).values
    model = _make_auto_arima(y, 52)
    fc = np.asarray(model.predict(n_periods=val_len), dtype=float)
    return model, fc


def sarima_future_forecast(full_y: pd.Series, horizon: int) -> tuple[object, np.ndarray]:
    """Refit on full history (through last observed week); forecast `horizon` steps."""
    y = full_y.astype(float).values
    model = _make_auto_arima(y, 52)
    fc = np.asarray(model.predict(n_periods=horizon), dtype=float)
    return model, fc
