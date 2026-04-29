"""Lag features, rolling stats, calendar & holiday flags — no future leakage."""

from __future__ import annotations

from datetime import timedelta

import holidays
import numpy as np
import pandas as pd


US_HOLIDAYS = holidays.US()


def week_contains_holiday(week_start: pd.Timestamp) -> int:
    ws = pd.Timestamp(week_start).normalize()
    for i in range(7):
        d = ws + timedelta(days=i)
        if d in US_HOLIDAYS:
            return 1
    return 0


def add_features(df: pd.DataFrame, rolling_window: int = 4) -> pd.DataFrame:
    """
    Expects columns: State, week_start, y sorted by week_start per state.
    Adds lags (t-1, t-7, t-30 weeks), rolling mean/std, dow/month/holiday flag.
    """
    out_frames = []
    for state in df["State"].unique():
        g = df[df["State"] == state].sort_values("week_start").copy()
        g["lag_1"] = g["y"].shift(1)
        g["lag_7"] = g["y"].shift(7)
        g["lag_30"] = g["y"].shift(30)

        g[f"roll_mean_{rolling_window}"] = g["y"].shift(1).rolling(rolling_window, min_periods=1).mean()
        g[f"roll_std_{rolling_window}"] = g["y"].shift(1).rolling(rolling_window, min_periods=1).std()

        g["day_of_week"] = g["week_start"].dt.dayofweek
        g["month"] = g["week_start"].dt.month
        g["week_of_year"] = g["week_start"].dt.isocalendar().week.astype(int)
        g["holiday_week"] = g["week_start"].map(week_contains_holiday)

        out_frames.append(g)
    return pd.concat(out_frames, ignore_index=True)


def feature_columns(rolling_window: int = 4) -> list[str]:
    return [
        "lag_1",
        "lag_7",
        "lag_30",
        f"roll_mean_{rolling_window}",
        f"roll_std_{rolling_window}",
        "day_of_week",
        "month",
        "week_of_year",
        "holiday_week",
    ]


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() == 0:
        return float("inf")
    return float(np.sqrt(np.mean((y_true[mask] - y_pred[mask]) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred) & (np.abs(y_true) > 1e-9)
    if mask.sum() == 0:
        return float("inf")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)
