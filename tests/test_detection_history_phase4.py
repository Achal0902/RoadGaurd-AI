"""PHASE 4 tests for detection history retrieval and export."""

from pathlib import Path
from datetime import date

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from streamlit.testing.v1 import AppTest

from database.models import Base
from services.history import history_statistics, history_to_csv, shape_history_rows


@pytest.fixture()
def isolated_repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import database.connection as connection
    import database.repository as repository

    engine = create_engine(
        f"sqlite:///{(tmp_path / 'history_phase4.db').as_posix()}",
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


def _event(detection_id: str, session_id: str, source: str, severity: str, timestamp: str, gps: bool):
    return {
        "detection_id": detection_id,
        "session_id": session_id,
        "object_class": "pothole",
        "severity": severity,
        "confidence": 0.91,
        "timestamp": timestamp,
        "source_type": source,
        "latitude": 23.0225 if gps else None,
        "longitude": 72.5714 if gps else None,
        "gps_accuracy_m": 8.0 if gps else None,
        "gps_timestamp": timestamp if gps else None,
        "location_source": "Browser GPS" if gps else "Unavailable",
        "location_verified": gps,
        "bbox": (10.0, 20.0, 100.0, 110.0),
        "frame_number": 12 if source == "Video" else None,
        "image_width": 640,
        "image_height": 480,
        "original_filename": "clip.mp4" if source == "Video" else None,
        "video_timestamp_sec": 0.48 if source == "Video" else None,
        "road_condition": "Moderate",
        "risk_level": "medium",
        "recommended_speed_kmh": 40,
        "status": "new",
    }


def test_history_filters_and_get_by_id(isolated_repository) -> None:
    repository = isolated_repository
    repository.insert_detection(
        _event("minor-id", "session-a", "Image", "Minor", "2026-11-01T10:00:00+00:00", True)
    )
    repository.insert_detection(
        _event("severe-id", "session-b", "Video", "Severe", "2026-11-10T10:00:00+00:00", False)
    )

    records = repository.filter_detection_history(
        start_date=date(2026, 11, 1),
        end_date=date(2026, 11, 30),
        severities=["Severe"],
        source_types=["Video"],
        session_id="session-b",
        gps_available=False,
        detection_id="severe",
    )
    assert len(records) == 1
    assert records[0]["detection_id"].startswith("severe")
    assert repository.get_detection("severe-id")["source_type"] == "Video"


def test_session_summaries_survive_and_are_grouped(isolated_repository) -> None:
    repository = isolated_repository
    repository.start_session("session-b", "Video", original_filename="clip.mp4")
    repository.insert_detection(
        _event("video-id", "session-b", "Video", "Minor", "2026-11-10T10:00:00+00:00", False)
    )
    repository.insert_detection(
        _event("video-id-2", "session-b", "Video", "Severe", "2026-11-10T10:01:00+00:00", False)
    )
    summary = repository.finalize_session("session-b", frame_count=24)
    assert summary["detection_count"] == 2
    assert summary["minor_count"] == 1
    assert summary["severe_count"] == 1
    assert summary["frame_count"] == 24
    assert repository.get_session_summary("session-b")["status"] == "completed"


def test_history_table_statistics_and_csv() -> None:
    records = [
        {"detection_id": "a", "session_id": "sa", "severity": "Minor", "confidence": 0.8,
         "timestamp": "2026-11-01T10:00:00+00:00", "source_type": "Image",
         "latitude": None, "longitude": None, "gps_accuracy_m": None,
         "road_condition": "Good", "risk_level": "low"},
        {"detection_id": "b", "session_id": "sb", "severity": "Severe", "confidence": 0.9,
         "timestamp": "2026-11-02T10:00:00+00:00", "source_type": "Webcam",
         "latitude": 23.0, "longitude": 72.0, "gps_accuracy_m": 5.0,
         "road_condition": "Poor", "risk_level": "high"},
    ]
    rows = shape_history_rows(records)
    assert len(rows) == 2
    assert rows[0]["pothole_count"] == 1
    assert history_statistics(records) == {
        "total": 2, "minor": 1, "moderate": 0, "severe": 1
    }
    csv_bytes = history_to_csv(records)
    assert b"detection_id" in csv_bytes
    assert b"b" in csv_bytes
