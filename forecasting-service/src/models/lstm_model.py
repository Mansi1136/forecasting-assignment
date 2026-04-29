"""LSTM one-step forecaster (PyTorch) on scaled sales; iterative multi-step forecast."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler

from src.config import settings


class LSTMForecaster(nn.Module):
    def __init__(self, seq_len: int, hidden: int = 48):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, batch_first=True)
        self.dropout = nn.Dropout(0.15)
        self.fc1 = nn.Linear(hidden, 24)
        self.fc2 = nn.Linear(24, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        last = self.dropout(last)
        h = torch.relu(self.fc1(last))
        return self.fc2(h)


def _make_sequences(y_scaled: np.ndarray, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    X, Y = [], []
    for i in range(seq_len, len(y_scaled)):
        X.append(y_scaled[i - seq_len : i])
        Y.append(y_scaled[i])
    return np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32)


def _train_loop(
    model: nn.Module,
    X: np.ndarray,
    Y: np.ndarray,
    epochs: int,
    batch_size: int,
) -> None:
    torch.manual_seed(settings.random_seed)
    device = torch.device("cpu")
    model = model.to(device)
    X_t = torch.tensor(X, dtype=torch.float32, device=device).unsqueeze(-1)
    Y_t = torch.tensor(Y, dtype=torch.float32, device=device).unsqueeze(-1)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    n = len(X_t)
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb, yb = X_t[idx], Y_t[idx]
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()


def train_lstm(
    train_y: pd.Series,
    seq_len: int | None = None,
) -> tuple[LSTMForecaster, MinMaxScaler, int]:
    sl = seq_len or settings.lstm_seq_len
    y = train_y.astype(float).values.reshape(-1, 1)
    scaler = MinMaxScaler()
    ys = scaler.fit_transform(y).ravel()

    X, Y = _make_sequences(ys, sl)
    if len(X) < 8:
        raise ValueError("Not enough rows to train LSTM.")

    model = LSTMForecaster(sl)
    _train_loop(model, X, Y, settings.lstm_epochs, min(settings.lstm_batch_size, len(X)))

    model.eval()
    return model, scaler, sl


def lstm_val_predict(
    train_y: pd.Series,
    full_series_for_context: pd.Series,
    val_len: int,
    seq_len: int | None = None,
) -> tuple[LSTMForecaster, MinMaxScaler, int, np.ndarray]:
    sl = seq_len or settings.lstm_seq_len
    model, scaler, sl = train_lstm(train_y, sl)

    device = torch.device("cpu")
    model = model.to(device)
    model.eval()

    full_y = full_series_for_context.astype(float).values.reshape(-1, 1)
    train_end = len(train_y)
    preds: list[float] = []

    with torch.no_grad():
        for t in range(train_end, train_end + val_len):
            window = full_y[:t]
            ws = scaler.transform(window)
            if len(ws) < sl:
                preds.append(float(full_y[t - 1].ravel()[0]))
                continue
            seq = ws[t - sl : t].astype(np.float32).reshape(1, sl, 1)
            xt = torch.tensor(seq, device=device)
            ph = model(xt).cpu().numpy()[0, 0]
            preds.append(float(scaler.inverse_transform([[ph]])[0, 0]))

    return model, scaler, sl, np.array(preds, dtype=float)


def lstm_forecast_future(
    full_y: pd.Series,
    horizon: int,
    seq_len: int | None = None,
) -> tuple[LSTMForecaster, MinMaxScaler, int, np.ndarray]:
    sl = seq_len or settings.lstm_seq_len
    model, scaler, sl = train_lstm(full_y, sl)

    device = torch.device("cpu")
    model = model.to(device)
    model.eval()

    series = full_y.astype(float).values.reshape(-1, 1).copy()
    preds: list[float] = []

    with torch.no_grad():
        for _ in range(horizon):
            ws = scaler.transform(series)
            seq = ws[-sl:].astype(np.float32).reshape(1, sl, 1)
            xt = torch.tensor(seq, device=device)
            ph = model(xt).cpu().numpy()[0, 0]
            yh = float(scaler.inverse_transform([[ph]])[0, 0])
            preds.append(yh)
            series = np.vstack([series, [[yh]]])

    return model, scaler, sl, np.array(preds, dtype=float)


def save_lstm(state: str, model: LSTMForecaster, scaler: MinMaxScaler, sl: int) -> None:
    base = settings.artifacts_dir / "models"
    base.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": model.state_dict(), "seq_len": sl, "module": "LSTMForecaster"},
        base / f"{state}_lstm.pt",
    )
    joblib.dump({"scaler": scaler, "seq_len": sl}, base / f"{state}_lstm_meta.joblib")
