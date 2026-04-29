"""Train and compare models per state; persist winners and forecasts."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
    return obj

import joblib
import numpy as np
import pandas as pd

from src.config import settings
from src.features import add_features, mape, rmse
from src.models import lstm_model as lstm_m
from src.models import prophet_model as ph_m
from src.models import sarima_model as sar_m
from src.models import xgboost_model as xgb_m
from src.preprocessing import parse_sales_csv, prepare_all_states, time_series_split


def summarize_best_models(registry: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """
    Aggregate how often each model won (lowest val RMSE) and average RMSE when chosen.
    Returns (human-readable report, summary dict for JSON).
    """
    from collections import Counter, defaultdict

    wins = Counter()
    rmse_when_won: dict[str, list[float]] = defaultdict(list)

    for state, row in registry.get("states", {}).items():
        best = row.get("best_model")
        if not best:
            continue
        wins[best] += 1
        br = row.get("best_rmse")
        if br is not None and isinstance(br, (int, float)) and math.isfinite(float(br)):
            rmse_when_won[best].append(float(br))

    total = sum(wins.values()) or 1
    lines: list[str] = []
    lines.append("Model selection summary (validation RMSE winner per state)")
    lines.append("=" * 55)
    lines.append(f"{'Model':<12} {'States won':>12} {'Share':>10} {'Avg RMSE (when won)*':>22}")
    lines.append("-" * 55)

    summary_models: dict[str, Any] = {}
    for model in sorted(wins.keys()):
        c = wins[model]
        pct = 100.0 * c / total
        avgs = rmse_when_won.get(model, [])
        avg_txt = f"{sum(avgs) / len(avgs):,.0f}" if avgs else "n/a"
        lines.append(f"{model:<12} {c:>12} {pct:>9.1f}% {avg_txt:>22}")
        summary_models[model] = {
            "states_won": c,
            "share_percent": round(pct, 2),
            "avg_rmse_when_won": round(sum(avgs) / len(avgs), 3) if avgs else None,
        }

    lines.append("-" * 55)
    lines.append(f"{'TOTAL':<12} {total:>12}")
    lines.append("")
    lines.append("*Average of best_rmse across states where that model won.")

    top = wins.most_common(1)
    if top:
        lines.append(f"Overall most-selected model: {top[0][0]} ({top[0][1]} states).")

    summary_dict = {
        "total_states": total,
        "models": summary_models,
        "overall_most_selected": top[0][0] if top else None,
    }
    return "\n".join(lines), summary_dict


def _ensure_artifacts() -> Path:
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    (settings.artifacts_dir / "models").mkdir(exist_ok=True)
    return settings.artifacts_dir


def train_one_state(state: str, panel: pd.DataFrame) -> dict[str, Any]:
    rw = settings.rolling_window_weeks
    val_w = settings.validation_weeks
    hz = settings.forecast_horizon_weeks

    s_sort = panel[panel["State"] == state].sort_values("week_start").reset_index(drop=True)
    train_raw, val_raw = time_series_split(s_sort, val_w)

    featured = add_features(s_sort.copy(), rolling_window=rw)
    train_df = featured[featured["week_start"].isin(train_raw["week_start"])].copy()
    val_df = featured[featured["week_start"].isin(val_raw["week_start"])].copy()

    metrics: dict[str, float] = {}

    # --- SARIMA ---
    try:
        _, fc_s = sar_m.sarima_val_predict(train_raw["y"].reset_index(drop=True), val_w)
        if len(fc_s) == val_w and np.all(np.isfinite(fc_s)):
            metrics["sarima_rmse"] = rmse(val_raw["y"].values, fc_s)
            metrics["sarima_mape"] = mape(val_raw["y"].values, fc_s)
        else:
            metrics["sarima_rmse"] = float("inf")
    except Exception:
        metrics["sarima_rmse"] = float("inf")

    # --- Prophet ---
    try:
        pm = ph_m.fit_prophet(train_raw[["week_start", "y"]])
        fc_p = ph_m.prophet_val_predict(pm, val_raw["week_start"])
        metrics["prophet_rmse"] = rmse(val_raw["y"].values, fc_p)
        metrics["prophet_mape"] = mape(val_raw["y"].values, fc_p)
    except Exception:
        metrics["prophet_rmse"] = float("inf")

    # --- XGBoost ---
    try:
        xgb_model, feats = xgb_m.fit_xgb(train_df, val_df, rw)
        va_clean = val_df.dropna(subset=feats + ["y"])
        fc_x = xgb_m.predict_xgb(xgb_model, feats, va_clean)
        metrics["xgboost_rmse"] = rmse(va_clean["y"].values, fc_x)
        metrics["xgboost_mape"] = mape(va_clean["y"].values, fc_x)
        joblib.dump(
            {"model": xgb_model, "features": feats},
            settings.artifacts_dir / "models" / f"{state}_xgb.joblib",
        )
    except Exception:
        metrics["xgboost_rmse"] = float("inf")

    # --- LSTM ---
    try:
        full_y_series = pd.concat([train_raw["y"], val_raw["y"]], ignore_index=True)
        _, _, _, fc_l = lstm_m.lstm_val_predict(
            train_raw["y"].reset_index(drop=True),
            full_y_series,
            val_w,
        )
        metrics["lstm_rmse"] = rmse(val_raw["y"].values, fc_l)
        metrics["lstm_mape"] = mape(val_raw["y"].values, fc_l)
    except Exception:
        metrics["lstm_rmse"] = float("inf")

    candidates = ["sarima", "prophet", "xgboost", "lstm"]
    best = min(candidates, key=lambda m: metrics.get(f"{m}_rmse", float("inf")))
    best_rmse = metrics.get(f"{best}_rmse", float("inf"))

    full_simple = s_sort[["State", "week_start", "y"]].copy()

    future_dates = pd.date_range(
        full_simple["week_start"].max() + pd.Timedelta(weeks=1),
        periods=hz,
        freq="W-MON",
    )
    future_week_starts = [d.strftime("%Y-%m-%d") for d in future_dates]

    forecasts_out: dict[str, list[float]] = {}

    try:
        sar_model, fc = sar_m.sarima_future_forecast(full_simple["y"], hz)
        forecasts_out["sarima"] = fc.tolist()
        joblib.dump(sar_model, settings.artifacts_dir / "models" / f"{state}_sarima.joblib")
    except Exception:
        pass

    try:
        ph_model, pfull = ph_m.prophet_future_forecast(full_simple[["week_start", "y"]], hz)
        forecasts_out["prophet"] = pfull["yhat"].tolist()
        joblib.dump(ph_model, settings.artifacts_dir / "models" / f"{state}_prophet.joblib")
    except Exception:
        pass

    try:
        fc_x2, _, _ = xgb_m.recursive_forecast_xgb(full_simple, hz, rw)
        forecasts_out["xgboost"] = fc_x2.tolist()
    except Exception:
        pass

    try:
        lstm_model, scaler_l, sl, fc_l2 = lstm_m.lstm_forecast_future(full_simple["y"], hz)
        forecasts_out["lstm"] = fc_l2.tolist()
        lstm_m.save_lstm(state, lstm_model, scaler_l, sl)
    except Exception:
        pass

    forecast_yhat = forecasts_out.get(best, [])
    if not forecast_yhat and forecasts_out:
        fk = next(iter(forecasts_out))
        forecast_yhat = forecasts_out[fk]

    result: dict[str, Any] = {
        "state": state,
        "best_model": best,
        "best_rmse": best_rmse,
        "metrics": metrics,
        "validation_weeks": val_w,
        "forecast_horizon_weeks": hz,
        "future_week_starts": future_week_starts,
        "forecast_yhat": forecast_yhat,
        "future_forecasts_by_model": forecasts_out,
    }
    return result


def run_training(
    csv_path: str | Path | None = None,
    limit_states: int | None = None,
    *,
    show_progress: bool = True,
) -> dict[str, Any]:
    path = Path(csv_path) if csv_path else settings.data_path
    _ensure_artifacts()

    raw = parse_sales_csv(path)
    panel, logs = prepare_all_states(raw)

    states = sorted(panel["State"].unique())
    if limit_states:
        states = states[:limit_states]

    registry: dict[str, Any] = {
        "data_path": str(path.resolve()),
        "validation_weeks": settings.validation_weeks,
        "forecast_horizon_weeks": settings.forecast_horizon_weeks,
        "states": {},
        "missing_value_handling": logs,
    }

    try:
        from tqdm import tqdm as _tqdm
    except ImportError:
        _tqdm = None  # type: ignore

    pbar = None
    if show_progress and _tqdm is not None:
        pbar = _tqdm(
            states,
            desc="States",
            unit="state",
            dynamic_ncols=True,
            mininterval=0.5,
        )

    for state in (pbar if pbar is not None else states):
        if pbar is not None:
            pbar.set_postfix_str(state[:24], refresh=False)
        registry["states"][state] = train_one_state(state, panel)

    if pbar is not None:
        pbar.close()

    out_path = settings.artifacts_dir / "registry.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(_json_safe(registry), f, indent=2, default=str)

    return registry
