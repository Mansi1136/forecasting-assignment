"""Load raw sales data, aggregate to weekly state totals, fill missing periods."""

from __future__ import annotations

import re
from typing import Tuple

import numpy as np
import pandas as pd


def _clean_amount(s: str | float) -> float:
    if pd.isna(s):
        return np.nan
    if isinstance(s, (int, float)):
        return float(s)
    s = str(s).strip().replace(",", "")
    s = re.sub(r"[^\d.\-]", "", s)
    return float(s) if s else np.nan


def parse_sales_csv(path: str | pd.PathLike) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df["Total"] = df["Total"].map(_clean_amount)
    df["State"] = df["State"].astype(str).str.strip()
    df["Category"] = df["Category"].astype(str).str.strip()

    # Mixed US date formats (m/d/y and d-m-y)
    df["Date"] = pd.to_datetime(df["Date"].astype(str).str.strip(), format="mixed", dayfirst=False)

    df = df.dropna(subset=["Date", "State", "Total"])
    df = df.sort_values(["State", "Date"])

    # Anchor every row to Monday of that calendar week (matches pd.date_range(..., freq="W-MON"))
    dt = df["Date"]
    df["week_start"] = (dt - pd.to_timedelta(dt.dt.weekday, unit="d")).dt.normalize()

    agg = (
        df.groupby(["State", "week_start"], as_index=False)["Total"]
        .sum()
        .rename(columns={"Total": "y"})
        .sort_values(["State", "week_start"])
    )

    return agg


def fill_missing_weeks(state_df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """
    Complete weekly calendar per state; interpolate missing y (linear), remaining edges ffill/bfill.
    Returns processed frame and quality stats for logging.
    """
    state = state_df["State"].iloc[0]
    sf = (
        state_df.sort_values("week_start")
        .drop_duplicates(subset=["week_start"])
        .set_index("week_start")["y"]
        .sort_index()
    )
    sf.index = pd.to_datetime(sf.index).normalize()
    idx = pd.date_range(sf.index.min(), sf.index.max(), freq="W-MON")
    full = sf.reindex(idx).rename_axis("week_start").reset_index()
    full["State"] = state
    missing_before = full["y"].isna().sum()

    full["y"] = full["y"].interpolate(method="linear", limit_direction="both")
    full["y"] = full["y"].ffill().bfill()

    stats = {
        "state": state,
        "missing_weeks_filled": int(missing_before),
        "rows": len(full),
    }
    return full, stats


def prepare_all_states(df: pd.DataFrame) -> Tuple[pd.DataFrame, list[dict]]:
    """Returns concatenated weekly panel and per-state missing-value stats."""
    frames = []
    logs = []
    for state in sorted(df["State"].unique()):
        sub = df[df["State"] == state].copy()
        filled, stats = fill_missing_weeks(sub)
        frames.append(filled)
        logs.append(stats)
    out = pd.concat(frames, ignore_index=True)
    return out, logs


def time_series_split(
    state_df: pd.DataFrame,
    val_weeks: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Chronological split: last `val_weeks` rows are validation (no shuffling).
    """
    s = state_df.sort_values("week_start").reset_index(drop=True)
    if len(s) <= val_weeks + 45:
        raise ValueError(
            f"Series too short for lag (t-30), LSTM, and validation: {len(s)} rows "
            f"(need > {val_weeks + 45})."
        )
    train = s.iloc[:-val_weeks].copy()
    val = s.iloc[-val_weeks:].copy()
    return train, val
