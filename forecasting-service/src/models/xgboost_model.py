"""XGBoost regressor on engineered lag / calendar features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb

from src.config import settings
from src.features import add_features, feature_columns


def fit_xgb(
    train_panel: pd.DataFrame,
    val_panel: pd.DataFrame,
    rolling_window: int | None = None,
) -> tuple[xgb.XGBRegressor, list[str]]:
    rw = rolling_window or settings.rolling_window_weeks
    feats = feature_columns(rw)

    tr = train_panel.dropna(subset=feats + ["y"])
    va = val_panel.dropna(subset=feats + ["y"])

    X_tr, y_tr = tr[feats], tr["y"]
    X_va, y_va = va[feats], va["y"]

    model = xgb.XGBRegressor(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=settings.random_seed,
        n_jobs=-1,
        early_stopping_rounds=40,
        objective="reg:squarederror",
    )
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)

    return model, feats


def predict_xgb(model: xgb.XGBRegressor, feats: list[str], df: pd.DataFrame) -> np.ndarray:
    req = list(feats)
    if "y" in df.columns:
        req.append("y")
    sub = df.dropna(subset=req)
    return model.predict(sub[feats])


def recursive_forecast_xgb(
    full_state_history: pd.DataFrame,
    horizon: int,
    rolling_window: int | None = None,
) -> tuple[np.ndarray, xgb.XGBRegressor, list[str]]:
    """
    Refit on full history each step; extend series with predictions for multi-step horizon.
    """
    rw = rolling_window or settings.rolling_window_weeks
    feats = feature_columns(rw)

    working = full_state_history.sort_values("week_start").reset_index(drop=True).copy()
    preds: list[float] = []

    model = xgb.XGBRegressor(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=settings.random_seed,
        n_jobs=-1,
        objective="reg:squarederror",
    )

    for _ in range(horizon):
        next_week = working["week_start"].max() + pd.Timedelta(weeks=1)
        tail = pd.DataFrame(
            {
                "State": [working["State"].iloc[0]],
                "week_start": [next_week],
                "y": [np.nan],
            }
        )
        working = pd.concat([working, tail], ignore_index=True)
        aug = add_features(working, rolling_window=rw)
        train_rows = aug.dropna(subset=feats + ["y"])
        model.fit(train_rows[feats], train_rows["y"])

        feat_row = aug[feats].iloc[[-1]]
        if feat_row.isna().any().any():
            feat_row = feat_row.ffill().fillna(0)

        y_hat = float(model.predict(feat_row)[0])
        preds.append(y_hat)
        working.loc[working.index[-1], "y"] = y_hat

    return np.array(preds, dtype=float), model, feats
