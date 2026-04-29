"""Application and training configuration."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FC_", env_file=".env", extra="ignore")

    project_root: Path = Path(__file__).resolve().parents[1]
    data_path: Path = Path(__file__).resolve().parents[1] / "data" / "raw" / "sales.csv"
    artifacts_dir: Path = Path(__file__).resolve().parents[1] / "artifacts"

    forecast_horizon_weeks: int = 8
    validation_weeks: int = 8
    rolling_window_weeks: int = 4
    lstm_seq_len: int = 24
    lstm_epochs: int = 20
    lstm_batch_size: int = 16
    random_seed: int = 42

    api_title: str = "State Sales Forecasting API"
    api_version: str = "1.0.0"


settings = Settings()
