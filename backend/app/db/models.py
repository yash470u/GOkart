"""Relational ORM schema for GOkart (aligned with ER Diagram Figure 3.6)."""

from __future__ import annotations

from datetime import datetime, timezone
from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class DatasetRecord(Base):
    __tablename__ = "datasets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    version: Mapped[str] = mapped_column(String(64), default="1.0")
    license_name: Mapped[str] = mapped_column(String(128), default="Research")
    input_format: Mapped[str] = mapped_column(String(64), default="isolated product images")
    num_classes: Mapped[int] = mapped_column(Integer, default=0)
    total_images: Mapped[int] = mapped_column(Integer, default=0)
    root_dir: Mapped[str] = mapped_column(String(512))
    manifest_path: Mapped[str] = mapped_column(String(512), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    sku_classes: Mapped[list["SkuClass"]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan"
    )
    experiment_runs: Mapped[list["ExperimentRun"]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan"
    )


class SkuClass(Base):
    __tablename__ = "sku_classes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id"), index=True)
    sku_code: Mapped[str] = mapped_column(String(64), index=True)
    label: Mapped[str] = mapped_column(String(256))
    class_idx: Mapped[int] = mapped_column(Integer)
    stage_introduced: Mapped[int] = mapped_column(Integer, default=1)
    sample_count: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(32), default="active")  # active / retired

    dataset: Mapped["DatasetRecord"] = relationship(back_populates="sku_classes")


class ExperimentRun(Base):
    __tablename__ = "experiment_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id"), index=True)
    run_name: Mapped[str] = mapped_column(String(160), unique=True, index=True)
    method: Mapped[str] = mapped_column(String(48), index=True)
    backbone: Mapped[str] = mapped_column(String(64), default="resnet18")
    head_type: Mapped[str] = mapped_column(String(32), default="linear")
    lambda_val: Mapped[float] = mapped_column(Float, default=0.0)
    fisher_mode: Mapped[str] = mapped_column(String(32), default="sampled")
    fisher_samples: Mapped[int] = mapped_column(Integer, default=512)
    gamma_decay: Mapped[float] = mapped_column(Float, default=0.9)
    epochs_per_stage: Mapped[int] = mapped_column(Integer, default=5)
    batch_size: Mapped[int] = mapped_column(Integer, default=32)
    learning_rate: Mapped[float] = mapped_column(Float, default=3e-4)
    seed: Mapped[int] = mapped_column(Integer, default=42)
    status: Mapped[str] = mapped_column(String(32), default="pending")  # pending/running/completed/failed
    error_message: Mapped[str] = mapped_column(Text, default="")
    avg_incremental_acc: Mapped[float | None] = mapped_column(Float, nullable=True)
    final_overall_acc: Mapped[float | None] = mapped_column(Float, nullable=True)
    final_old_acc: Mapped[float | None] = mapped_column(Float, nullable=True)
    final_new_acc: Mapped[float | None] = mapped_column(Float, nullable=True)
    final_forgetting_phi: Mapped[float | None] = mapped_column(Float, nullable=True)
    total_train_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    peak_storage_bytes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    mean_inference_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    metrics_json_path: Mapped[str] = mapped_column(String(512), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    dataset: Mapped["DatasetRecord"] = relationship(back_populates="experiment_runs")
    stages: Mapped[list["StageRun"]] = relationship(
        back_populates="run", cascade="all, delete-orphan", order_by="StageRun.stage_idx"
    )


class StageRun(Base):
    __tablename__ = "stage_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("experiment_runs.id"), index=True)
    stage_idx: Mapped[int] = mapped_column(Integer)
    num_seen_classes: Mapped[int] = mapped_column(Integer)
    acc_overall: Mapped[float] = mapped_column(Float)
    acc_old: Mapped[float | None] = mapped_column(Float, nullable=True)
    acc_new: Mapped[float] = mapped_column(Float)
    forgetting_phi: Mapped[float | None] = mapped_column(Float, nullable=True)
    stage_time_sec: Mapped[float] = mapped_column(Float)
    fisher_time_sec: Mapped[float] = mapped_column(Float, default=0.0)
    inference_ms_per_image: Mapped[float] = mapped_column(Float, default=0.0)
    per_stage_acc_json: Mapped[str] = mapped_column(Text, default="{}")
    per_class_acc_json: Mapped[str] = mapped_column(Text, default="{}")
    confusion_matrix_json: Mapped[str] = mapped_column(Text, default="[]")

    run: Mapped["ExperimentRun"] = relationship(back_populates="stages")
    checkpoint: Mapped["Checkpoint | None"] = relationship(
        back_populates="stage_run", uselist=False, cascade="all, delete-orphan"
    )


class Checkpoint(Base):
    __tablename__ = "checkpoints"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    stage_run_id: Mapped[int] = mapped_column(ForeignKey("stage_runs.id"), unique=True, index=True)
    weights_path: Mapped[str] = mapped_column(String(512))
    ewc_state_path: Mapped[str] = mapped_column(String(512), default="")
    class_names_json: Mapped[str] = mapped_column(Text, default="[]")
    size_model_bytes: Mapped[int] = mapped_column(Integer, default=0)
    size_fisher_bytes: Mapped[int] = mapped_column(Integer, default=0)
    size_anchor_bytes: Mapped[int] = mapped_column(Integer, default=0)
    size_replay_bytes: Mapped[int] = mapped_column(Integer, default=0)
    total_storage_bytes: Mapped[int] = mapped_column(Integer, default=0)
    is_active: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    stage_run: Mapped["StageRun"] = relationship(back_populates="checkpoint")
    predictions: Mapped[list["PredictionLog"]] = relationship(
        back_populates="checkpoint", cascade="all, delete-orphan"
    )


class PredictionLog(Base):
    __tablename__ = "prediction_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    checkpoint_id: Mapped[int] = mapped_column(ForeignKey("checkpoints.id"), index=True)
    image_name: Mapped[str] = mapped_column(String(256))
    top1_sku: Mapped[str] = mapped_column(String(256))
    confidence: Mapped[float] = mapped_column(Float)
    entropy: Mapped[float] = mapped_column(Float, default=0.0)
    is_ood_rejected: Mapped[bool] = mapped_column(Boolean, default=False)
    inference_ms: Mapped[float] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    checkpoint: Mapped["Checkpoint"] = relationship(back_populates="predictions")
