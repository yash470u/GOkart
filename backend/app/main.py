"""FastAPI entrypoint for the GOkart Continual Learning Platform."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api import analytics, catalog, inference, training
from app.config import ARTIFACTS_DIR, STORAGE_DIR, settings
from app.db.database import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    description="Class-Incremental Grocery Product Recognition Using Elastic Weight Consolidation (EWC)",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_origin_regex=settings.cors_origin_regex or None,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(catalog.router, prefix=settings.api_prefix)
app.include_router(training.router, prefix=settings.api_prefix)
app.include_router(inference.router, prefix=settings.api_prefix)
app.include_router(analytics.router, prefix=settings.api_prefix)

ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/artifacts", StaticFiles(directory=str(ARTIFACTS_DIR)), name="artifacts")

DEMO_SAMPLES_DIR = STORAGE_DIR / "demo_samples"
DEMO_SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/demo-samples", StaticFiles(directory=str(DEMO_SAMPLES_DIR)), name="demo-samples")


@app.get("/health")
def health_check() -> dict:
    return {"status": "ok", "service": settings.app_name}
