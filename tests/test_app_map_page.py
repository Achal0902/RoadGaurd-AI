"""Page-level PHASE 5 tests for the interactive GPS map screen."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from streamlit.testing.v1 import AppTest

from database.models import Base
from services.gps import GpsLocation

from auth_helpers import set_page, sign_in

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "app1.py"


@pytest.fixture()
def isolated_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Point the app at a temporary SQLite database."""
    import database.connection as connection
    import database.repository as repository

    engine = create_engine(
        f"sqlite:///{(tmp_path / 'map_page.db').as_posix()}",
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


def _event(
    detection_id: str,
    severity: str,
    timestamp: str,
    latitude: float,
    longitude: float,
) -> dict[str, Any]:
    return {
        "detection_id": detection_id,
        "confidence": 0.8,
        "severity": severity,
        "timestamp": timestamp,
        "gps_timestamp": timestamp,
        "source_type": "webcam",
        "gps_accuracy_m": 7.0,
        "location_source": "live GPS",
        "latitude": latitude,
        "longitude": longitude,
        "road_condition": "Moderate",
        "risk_level": "medium",
        "status": "new",
    }


def _map_app() -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=120)
    set_page(app, "map")
    sign_in(app)
    return app


def test_map_page_renders_records_stats_and_filters(isolated_database) -> None:
    isolated_database.insert_detection(
        _event("minor", "Minor", "2026-01-05T10:00:00+00:00", 28.0, 77.0)
    )
    isolated_database.insert_detection(
        _event("moderate", "Moderate", "2026-01-10T10:00:00+00:00", 28.5, 77.5)
    )
    isolated_database.insert_detection(
        _event("severe", "Severe", "2026-02-01T10:00:00+00:00", 29.0, 78.0)
    )
    no_gps = _event("no-gps", "Minor", "2026-01-20T10:00:00+00:00", 0.0, 0.0)
    no_gps.update(
        latitude=None,
        longitude=None,
        gps_accuracy_m=None,
        gps_timestamp=None,
        location_source="unavailable",
    )
    isolated_database.insert_detection(no_gps)

    app = _map_app()
    app.run()
    assert not app.exception
    assert [(metric.label, metric.value) for metric in app.metric[:5]] == [
        ("Total GPS-tagged", "3"),
        ("Shown by filters", "3"),
        ("Minor potholes", "1"),
        ("Moderate potholes", "1"),
        ("Severe potholes", "1"),
    ]
    assert [(metric.label, metric.value) for metric in app.metric[5:]] == [
        ("Low road risk", "0"),
        ("Medium road risk", "3"),
        ("High road risk", "0"),
    ]
    assert app.multiselect[0].value == ["Minor", "Moderate", "Severe"]
    assert app.date_input[0].value == date(2026, 1, 5)
    assert app.date_input[1].value == date(2026, 2, 1)
    assert "Current user location is unavailable" in app.caption[0].value

    app.multiselect[0].set_value(["Severe"])
    app.run()
    assert not app.exception
    assert app.metric[1].value == "1"
    assert app.metric[4].value == "1"
    assert app.metric[0].value == "3"

    app.date_input[0].set_value(date(2026, 1, 1))
    app.date_input[1].set_value(date(2026, 1, 20))
    app.run()
    assert not app.exception
    assert app.metric[1].value == "0"
    assert any("No saved GPS potholes match" in info.value for info in app.info)


def test_map_page_shows_current_location_separately(isolated_database) -> None:
    isolated_database.insert_detection(
        _event("minor", "Minor", "2026-01-05T10:00:00+00:00", 28.0, 77.0)
    )
    app = _map_app()
    app.session_state["gps_location"] = GpsLocation(
        latitude=22.5726, longitude=88.3639, accuracy_m=15.0, timestamp="2026-01-05T10:00:00+00:00"
    )
    app.run()
    assert not app.exception
    assert any("22.572600" in caption.value and "15.0 m" in caption.value for caption in app.caption)


def test_map_page_empty_state(isolated_database) -> None:
    app = _map_app()
    app.run()
    assert not app.exception
    assert not app.metric
    assert any("No GPS-tagged potholes have been saved yet" in info.value for info in app.info)
