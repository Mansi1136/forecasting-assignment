# Forecasting assignment

End-to-end **weekly state-level sales forecasting**: train multiple models (SARIMA, Prophet, XGBoost, LSTM), pick the best per state by validation RMSE, and serve **8-week** forecasts through a **FastAPI** service.

**Repository (GitHub):** [Mansi1136/forecasting-assignment](https://github.com/dil-Rchigatapu/forecasting-assignment)

---

## What lives where

| Path | Purpose |
|------|--------|
| [`forecasting-service/`](forecasting-service/) | **Application code** — data pipeline, training, models, REST API, `requirements.txt`, Dockerfile |
| [`forecasting-service/README.md`](forecasting-service/README.md) | **Full setup, training, API, and design notes** — start here for install and commands |
| [`case-study/`](case-study/) | Original assignment materials (PDF / Excel) |
| [`video/`](video/) | Local recording notes (e.g. demo commands). The `video/` folder is **gitignored** and is not on GitHub. |

---

## Quick start

All commands assume a terminal open in **`forecasting-service`**:

```powershell
cd forecasting-service
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONPATH = (Get-Location).Path
```

**Train** (full run can take many hours; use `--limit-states` for a quick test):

```powershell
.\.venv\Scripts\python.exe scripts\train.py
```

**Run the API** (after `artifacts/registry.json` exists):

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Open **http://127.0.0.1:8000/docs** (root `/` redirects to Swagger).

Details, env vars, and endpoint table: **[forecasting-service/README.md](forecasting-service/README.md)**.

---

## Artifacts (after training)

Generated under **`forecasting-service/artifacts/`** (not always committed; regenerate with `scripts/train.py`):

- `registry.json` — per-state metrics and 8-week forecasts  
- `model_selection_report.txt` / `model_selection_summary.json` — which model won how often  

---

## License / course use

Use and submit per your course policy. Dataset source is described in the service README.
