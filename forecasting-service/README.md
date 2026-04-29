# State Sales Forecasting Service

End-to-end weekly sales forecasting **by US state** from the case-study beverage dataset (historical totals aggregated across categories). The pipeline cleans mixed date formats, fills missing weeks, engineers lag/calendar/holiday features, trains four model families, selects the best model by validation RMSE per state, and exposes predictions through a FastAPI backend.

## Dataset

Source used for this repo: [Google Sheet export](https://docs.google.com/spreadsheets/d/1I1sFHSOZa9tdQfCahF1W71L4hPrJxkf1/export?format=csv&gid=1562810345) (same as linked in the assignment PDF). Columns: `State`, `Date`, `Total`, `Category`.

Place (or refresh) the CSV at:

```
data/raw/sales.csv
```

## Requirements

- Python 3.11+ (PyTorch LSTM; **3.11–3.12** recommended for Prophet/pmdarima wheels when using all models)
- Windows / macOS / Linux

Install dependencies:

```bash
cd forecasting-service
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS/Linux
pip install -r requirements.txt
```

Set `PYTHONPATH` to the project root (or run from this directory as below).

## Training

Trains **SARIMA** (pmdarima), **Prophet**, **XGBoost** (lag features), and **LSTM** (TensorFlow); compares validation performance; writes `artifacts/registry.json` and optional model files under `artifacts/models/`.

```bash
cd forecasting-service
set PYTHONPATH=%CD%            # Windows cmd
# export PYTHONPATH=$PWD       # bash

python scripts/train.py
```

Fast iteration (first 3 states only):

```bash
python scripts/train.py --limit-states 3
```

If the script name is wrong - use `python scripts/train.py`. Full training for **all states** can take **several hours** on a laptop (Prophet’s Stan backend, `pmdarima` auto-ARIMA, and two PyTorch LSTM fits per state). Use `--limit-states` for demos; run the full job overnight or on a workstation. See `FC_LSTM_EPOCHS` in `src/config.py` to trade speed for accuracy.

## API

After training exists:

```bash
set PYTHONPATH=%CD%
uvicorn app.main:app --reload --port 8000
```

Open interactive docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

| Endpoint | Description |
|----------|-------------|
| `GET /health` | Liveness and registry status |
| `GET /v1/states` | List states with forecasts |
| `GET /v1/forecast/{state}` | Next **8 weeks** from the winning model |
| `GET /v1/compare/{state}` | Validation metrics + all model future tracks |
| `POST /admin/reload-registry` | Reload `registry.json` after retraining |

Example:

```bash
curl "http://127.0.0.1:8000/v1/forecast/California"
```

## Design summary

| Piece | Behavior |
|-------|-----------|
| **Missing data** | Weekly grid per state; linear interpolation + edge fill |
| **Seasonality / trend** | SARIMA with weekly seasonality when enough history; Prophet yearly seasonality; ML models use lags and calendar features |
| **Feature engineering** | `lag_1`, `lag_7`, `lag_30` (weeks), rolling mean/std (shifted to avoid leakage), day-of-week, month, week-of-year, US holiday-in-week flag |
| **Validation** | Last **8 weeks** held out chronologically (no random split) |
| **Forecast horizon** | **8 weeks** ahead from the last observed week |

## Docker

```bash
docker build -t sales-forecast .
docker run -p 8000:8000 -v %cd%/artifacts:/app/artifacts sales-forecast
```

Mount a pre-built `artifacts/` volume or run training inside the container first.

## Video walkthrough (assignment)

Suggested **2–4 minute** outline:

1. Show `data/raw/sales.csv` and README problem statement.
2. Run `python scripts/train.py --limit-states 3` (or full run if time permits); open `artifacts/registry.json` and point out `best_model` + `metrics`.
3. Start `uvicorn`, open `/docs`, call `/v1/forecast/California` (or another state).
4. Briefly show `src/features.py` (lags + holidays) and `src/training.py` (model loop).

Record with OBS, Teams, or PowerPoint screen recording; narrate preprocessing, model comparison, and API.

## Project layout

```
forecasting-service/
  app/                 # FastAPI
  src/
    preprocessing.py   # Load, weekly agg, imputation
    features.py        # Lags, rolling stats, holidays
    models/            # SARIMA, Prophet, XGBoost, LSTM
    training.py        # Compare + registry
  scripts/train.py
  data/raw/sales.csv
  artifacts/           # Created by training (gitignored)
```

## Notes

- **Production hardening** would add authentication on `/admin/*`, structured logging, model registry in object storage, and async training jobs.
- TensorFlow LSTM training time can be reduced by lowering `FC_LSTM_EPOCHS` (see `src/config.py` / env).

## Author 
Mansi
