"""Tests for the data-backed Streamlit home dashboard."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from streamlit.testing.v1 import AppTest

from database.models import Base

from auth_helpers import set_page

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "app1.py"


@pytest.fixture()
def isolated_repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import database.connection as connection
    import database.repository as repository

    engine = create_engine(
        f"sqlite:///{(tmp_path / 'home_dashboard.db').as_posix()}",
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


def _insert_detection(repository, detection_id: str, session_id: str, source: str) -> None:
    repository.insert_detection({
        "detection_id": detection_id,
        "session_id": session_id,
        "confidence": 0.9,
        "severity": "Minor",
        "timestamp": "2026-11-20T08:00:00+00:00",
        "source_type": source,
        "location_source": "Unavailable",
        "road_condition": "Good",
        "risk_level": "low",
    })


def _home_app() -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=120)
    set_page(app, "home")
    return app


def test_home_dashboard_uses_saved_detection_and_completed_session_counts(
    isolated_repository,
) -> None:
    repository = isolated_repository
    repository.start_session("image-session", "Image", original_filename="road.jpg")
    _insert_detection(repository, "image-detection", "image-session", "Image")
    repository.finalize_session("image-session", frame_count=1)

    repository.start_session("video-session", "Video", original_filename="road.mp4")
    repository.finalize_session("video-session", frame_count=24)

    app = _home_app()
    app.run()
    assert not app.exception
    assert [(metric.label, metric.value) for metric in app.metric] == [
        ("Total potholes detected", "1"),
        ("Images processed", "1"),
        ("Videos processed", "1"),
        ("Detection system", "Available"),
    ]

    rendered_markup = "\n".join(str(element.value) for element in app.markdown)
    button_labels = [button.label for button in app.button]
    assert any("Start Detection" in label for label in button_labels)
    assert any("Explore Project" in label for label in button_labels)
    assert "Detection Analytics" in rendered_markup
    assert "YOLO model" in rendered_markup
    assert "Detection module" in rendered_markup
    assert "Application" in rendered_markup
    assert "Make Every Journey Safer" in rendered_markup
    assert "0.94" not in rendered_markup
    assert "3 OBJECTS" not in rendered_markup
    assert "95%+" not in rendered_markup


def test_home_dashboard_shows_placeholders_without_saved_data(isolated_repository) -> None:
    app = _home_app()
    app.run()
    assert not app.exception
    assert [(metric.label, metric.value) for metric in app.metric[:3]] == [
        ("Total potholes detected", "No data yet"),
        ("Images processed", "No data yet"),
        ("Videos processed", "No data yet"),
    ]
