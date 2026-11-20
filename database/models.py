"""SQLAlchemy models for persisted pothole detections."""

from __future__ import annotations

from datetime import datetime
from uuid import uuid4

from sqlalchemy import DateTime, Float, Index, Integer, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Base class for database models."""


class PotholeDetection(Base):
    """A single detection event, optionally associated with GPS."""

    __tablename__ = "pothole_detections"
    __table_args__ = (
        Index("ix_pothole_detections_location", "latitude", "longitude"),
        Index("ix_pothole_detections_timestamp", "timestamp"),
        Index("ix_pothole_detections_source_type", "source_type"),
        Index("ix_pothole_detections_severity", "severity"),
        Index("ix_pothole_detections_session_id", "session_id"),
    )

    detection_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid4())
    )
    session_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    severity: Mapped[str] = mapped_column(String(20), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    source_type: Mapped[str] = mapped_column(String(30), nullable=False)
    gps_accuracy_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    location_source: Mapped[str] = mapped_column(String(30), nullable=False)
    road_condition: Mapped[str] = mapped_column(String(20), nullable=False)
    risk_level: Mapped[str] = mapped_column(String(20), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="new")
    object_class: Mapped[str | None] = mapped_column(String(50), nullable=True)
    bbox_x1: Mapped[float | None] = mapped_column(Float, nullable=True)
    bbox_y1: Mapped[float | None] = mapped_column(Float, nullable=True)
    bbox_x2: Mapped[float | None] = mapped_column(Float, nullable=True)
    bbox_y2: Mapped[float | None] = mapped_column(Float, nullable=True)
    frame_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    image_width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    image_height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    original_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    video_timestamp_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    recommended_speed_kmh: Mapped[int | None] = mapped_column(Integer, nullable=True)
    original_image_reference: Mapped[str | None] = mapped_column(String(500), nullable=True)
    annotated_image_reference: Mapped[str | None] = mapped_column(String(500), nullable=True)
    annotated_video_reference: Mapped[str | None] = mapped_column(String(500), nullable=True)


class DetectionSession(Base):
    """Session-level summary shared by image, video, and webcam processing."""

    __tablename__ = "detection_sessions"
    __table_args__ = (
        Index("ix_detection_sessions_timestamp", "started_at"),
        Index("ix_detection_sessions_source", "source_type"),
    )

    session_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    source_type: Mapped[str] = mapped_column(String(30), nullable=False)
    original_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    frame_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    detection_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    minor_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    moderate_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    severe_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    road_condition: Mapped[str | None] = mapped_column(String(20), nullable=True)
    risk_level: Mapped[str | None] = mapped_column(String(20), nullable=True)
    recommended_speed_kmh: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="active")
