"""Tests for event-based detection storage and session summaries."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.models import Base


@pytest.fixture()
def isolated_repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import database.connection as connection
    import database.repository as repository

    engine = create_engine(
        f"sqlite:///{(tmp_path / 'phase2.db').as_posix()}",
        future=True,
        connect_args={"check_same_thread": False},
    )
    session_factory = sessionmaker(
        bind=engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
        future=True,
    )
    Base.metadata.create_all(engine)
    monkeypatch.setattr(connection, "engine", engine)
    monkeypatch.setattr(connection, "SessionLocal", session_factory)
    monkeypatch.setattr(repository, "initialize_database", lambda: None)
    yield repository
    engine.dispose()


def _event(session_id: str, severity: str, source_type: str, **overrides):
    event = {
        "session_id": session_id,
        "object_class": "pothole",
        "severity": severity,
        "confidence": 0.87,
        "timestamp": "2026-11-20T08:00:00+00:00",
        "source_type": source_type,
        "location_source": "Unavailable",
        "latitude": None,
        "longitude": None,
        "gps_accuracy_m": None,
        "bbox": (10.0, 20.0, 50.0, 80.0),
        "frame_number": 12,
        "image_width": 640,
        "image_height": 480,
        "original_filename": "clip.mp4" if source_type == "Video" else None,
        "video_timestamp_sec": 0.48 if source_type == "Video" else None,
        "road_condition": "Moderate",
        "risk_level": "medium",
        "recommended_speed_kmh": 40,
        "status": "new",
    }
    event.update(overrides)
    return event


def test_session_summary_tracks_counts_across_event_storage(isolated_repository) -> None:
    repository = isolated_repository
    repository.start_session("video-session", "Video", original_filename="clip.mp4")

    repository.insert_detection(_event("video-session", "Minor", "Video"))
    repository.insert_detection(_event("video-session", "Moderate", "Video"))
    repository.insert_detection(_event("video-session", "Severe", "Video"))

    summary = repository.finalize_session(
        "video-session",
        frame_count=24,
        road_condition="Poor",
        risk_level="high",
        recommended_speed_kmh=20,
    )
    assert summary is not None
    assert summary["detection_count"] == 3
    assert summary["minor_count"] == 1
    assert summary["moderate_count"] == 1
    assert summary["severe_count"] == 1
    assert summary["frame_count"] == 24
    assert summary["status"] == "completed"


def test_missing_gps_events_are_preserved(isolated_repository) -> None:
    repository = isolated_repository
    record = repository.insert_detection(
        _event("webcam-session", "Minor", "Webcam")
    )
    assert record.latitude is None
    assert record.longitude is None
    assert record.location_source == "Unavailable"


def test_video_event_has_frame_and_timestamp(isolated_repository) -> None:
    repository = isolated_repository
    record = repository.insert_detection(
        _event("video-session", "Minor", "Video")
    )
    assert record.frame_number == 12
    assert record.video_timestamp_sec == 0.48
    assert record.original_filename == "clip.mp4"
