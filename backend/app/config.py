"""Configuration and path management for GOkart."""

from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parents[2]
STORAGE_DIR = ROOT_DIR / "storage"
DATASETS_DIR = STORAGE_DIR / "datasets"
CHECKPOINTS_DIR = STORAGE_DIR / "checkpoints"
ARTIFACTS_DIR = STORAGE_DIR / "artifacts"
UPLOADS_DIR = STORAGE_DIR / "uploads"


class Settings(BaseSettings):
    """Application settings with sensible defaults for local RTX 4050 execution."""

    model_config = SettingsConfigDict(env_prefix="GOKART_", extra="ignore")

    app_name: str = "GOkart Continual Learning Platform"
    api_prefix: str = "/api"
    database_url: str = f"sqlite:///{(STORAGE_DIR / 'gokart.db').as_posix()}"
    default_backbone: str = "resnet18"
    default_image_size: int = 224
    default_batch_size: int = 32
    default_num_workers: int = 0  # Safe default on Windows; configurable per run
    default_seed: int = 42
    ood_confidence_threshold: float = 0.45
    model_cache_size: int = 6
    cors_origins: list[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]
    cors_origin_regex: str = ""


settings = Settings()

for _dir in (STORAGE_DIR, DATASETS_DIR, CHECKPOINTS_DIR, ARTIFACTS_DIR, UPLOADS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)
