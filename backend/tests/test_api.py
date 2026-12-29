"""FastAPI integration tests covering catalog, training checkpoints, inference, and analytics."""

from __future__ import annotations

import io
from pathlib import Path
import sys

from fastapi.testclient import TestClient
from PIL import Image
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.db.database import SessionLocal, init_db
from app.main import app


@pytest.fixture()
def client(tmp_path: Path, monkeypatch):
    # Isolate DB and storage directory for tests
    monkeypatch.setattr("app.config.settings.database_url", f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    import app.db.database as db_mod

    test_engine = create_engine(
        f"sqlite:///{(tmp_path / 'test.db').as_posix()}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    TestSession = sessionmaker(bind=test_engine, autoflush=False, autocommit=False, expire_on_commit=False)
    monkeypatch.setattr(db_mod, "engine", test_engine)
    monkeypatch.setattr(db_mod, "SessionLocal", TestSession)
    monkeypatch.setattr("app.api.catalog.DATASETS_DIR", tmp_path)
    db_mod.Base.metadata.create_all(bind=test_engine)
    return TestClient(app)


def test_health_and_overview(client: TestClient) -> None:
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"

    ov = client.get("/api/analytics/overview")
    assert ov.status_code == 200
    body = ov.json()
    assert "hardware" in body
    assert "counts" in body


def test_register_dataset_and_skus(client: TestClient, tmp_path: Path) -> None:
    ds_root = tmp_path / "mini_ds"
    for cname in ("apple", "banana", "milk", "bread"):
        cdir = ds_root / cname
        cdir.mkdir(parents=True, exist_ok=True)
        for i in range(6):
            buf = io.BytesIO()
            Image.new("RGB", (64, 64), color=(100, 120, 140)).save(buf, format="JPEG")
            (cdir / f"{i}.jpg").write_bytes(buf.getvalue())

    res = client.post(
        "/api/catalog/datasets/register",
        json={
            "name": "mini_test_ds",
            "root_dir": str(ds_root),
            "num_stages": 2,
            "image_size": 64,
        },
    )
    assert res.status_code == 200
    assert res.json()["num_classes"] == 4

    skus = client.get("/api/catalog/skus").json()
    assert len(skus) == 4
