"""PHASE 5 tests for interactive GPS pothole mapping."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import folium
import pytest
from folium.plugins import HeatMap, MarkerCluster
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.models import Base
from services.gps import GpsLocation
from services.pothole_map import (
    SEVERITIES,
    SEVERITY_COLORS,
    build_map,
    filter_detections,
    has_valid_coordinates,
    record_date,
    render_map,
    road_risk_statistics,
    severity_statistics,
)


def _record(detection_id: str, severity: str, timestamp: str, **overrides: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "detection_id": detection_id,
        "latitude": 28.6139,
        "longitude": 77.2090,
        "severity": severity,
        "confidence": 0.87,
        "timestamp": timestamp,
        "source_type": "webcam",
        "gps_accuracy_m": 8.0,
    }
    record.update(overrides)
    return record


def _markers(pothole_map: folium.Map) -> list[folium.Marker]:
    return [child for child in pothole_map._children.values() if isinstance(child, folium.Marker)]


def _popup(marker: folium.Marker) -> str:
    for child in marker._children.values():
        if isinstance(child, folium.Popup):
            return child.html.render()
    raise AssertionError("Marker has no popup")


def _tooltip(marker: folium.Marker) -> str:
    for child in marker._children.values():
        if isinstance(child, folium.Tooltip):
            return str(child.text)
    raise AssertionError("Marker has no tooltip")


@pytest.fixture()
def temporary_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Bind repository/session helpers to an isolated SQLite file."""
    import database.connection as connection
    import database.repository as repository

    engine = create_engine(
        f"sqlite:///{(tmp_path / 'pothole_map.db').as_posix()}",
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


def test_severity_colors_match_requirements() -> None:
    assert SEVERITY_COLORS == {"Minor": "green", "Moderate": "orange", "Severe": "red"}
    assert SEVERITIES == ("Minor", "Moderate", "Severe")


def test_filter_by_severity() -> None:
    records = [
        _record("a", "Minor", "2026-01-01T10:00:00+00:00"),
        _record("b", "Moderate", "2026-01-02T10:00:00+00:00"),
        _record("c", "Severe", "2026-01-03T10:00:00+00:00"),
    ]
    filtered = filter_detections(records, ["Severe"], None, None)
    assert [record["detection_id"] for record in filtered] == ["c"]
    assert len(filter_detections(records, [], None, None)) == 3


def test_filter_by_inclusive_date_range() -> None:
    records = [
        _record("early", "Minor", "2026-01-01T10:00:00+00:00"),
        _record("middle", "Moderate", "2026-01-10T10:00:00+00:00"),
        _record("late", "Severe", "2026-02-01T10:00:00+00:00"),
    ]
    filtered = filter_detections(
        records, list(SEVERITIES), date(2026, 1, 5), date(2026, 1, 20)
    )
    assert [record["detection_id"] for record in filtered] == ["middle"]
    on_boundary = filter_detections(
        records, list(SEVERITIES), date(2026, 1, 10), date(2026, 1, 10)
    )
    assert [record["detection_id"] for record in on_boundary] == ["middle"]


def test_missing_or_invalid_coordinates_are_never_mappable() -> None:
    records = [
        _record("valid", "Minor", "2026-01-01T10:00:00+00:00"),
        _record("no-lat", "Minor", "2026-01-01T10:00:00+00:00", latitude=None),
        _record("no-lon", "Minor", "2026-01-01T10:00:00+00:00", longitude=None),
        _record("nan-lat", "Minor", "2026-01-01T10:00:00+00:00", latitude=float("nan")),
        _record("out-of-range", "Minor", "2026-01-01T10:00:00+00:00", longitude=181.0),
        _record("text", "Minor", "2026-01-01T10:00:00+00:00", latitude="28.6"),
    ]
    assert [record["detection_id"] for record in records if has_valid_coordinates(record)] == [
        "valid"
    ]
    assert [
        record["detection_id"]
        for record in filter_detections(records, list(SEVERITIES), None, None)
    ] == ["valid"]
    assert len(_markers(build_map(records))) == 1


def test_marker_colors_severity_and_current_location() -> None:
    records = [
        _record("minor", "Minor", "2026-01-01T10:00:00+00:00", latitude=28.0, longitude=77.0),
        _record("moderate", "Moderate", "2026-01-02T10:00:00+00:00", latitude=29.0, longitude=78.0),
        _record("severe", "Severe", "2026-01-03T10:00:00+00:00", latitude=30.0, longitude=79.0),
    ]
    user = GpsLocation(28.5, 77.5, 12.0, "2026-01-03T10:01:00+00:00")
    pothole_map = build_map(records, user)
    markers = _markers(pothole_map)

    assert "openstreetmap" in pothole_map._children
    assert len(markers) == 4
    colors = [(record["severity"], marker.icon.color) for record, marker in zip(records, markers)]
    assert colors == [("Minor", "green"), ("Moderate", "orange"), ("Severe", "red")]

    user_marker = markers[-1]
    assert user_marker.icon.color == "blue"
    assert user_marker.location == [28.5, 77.5]
    assert _tooltip(user_marker) == "Current user location"
    assert "Accuracy: 12.0 m" in _popup(user_marker)
    assert all("pothole" in _tooltip(marker) for marker in markers[:3])


def test_popup_has_required_fields_and_is_escaped() -> None:
    record = _record(
        "id-123",
        "Severe",
        "2026-01-10T12:34:56+00:00",
        latitude=28.612345,
        longitude=77.209012,
        confidence=0.9123,
        gps_accuracy_m=4.26,
        source_type="<script>alert(1)</script>",
    )
    popup = _popup(_markers(build_map([record]))[0])

    for label in (
        "Detection ID",
        "Latitude",
        "Longitude",
        "Severity",
        "Confidence",
        "Timestamp",
        "GPS accuracy",
        "Source type",
    ):
        assert label in popup
    assert "id-123" in popup
    assert "28.612345" in popup and "77.209012" in popup
    assert "Severe" in popup and "91.2%" in popup and "2026-01-10T12:34:56+00:00" in popup
    assert "4.3 m" in popup
    assert "&lt;script&gt;" in popup and "<script>" not in popup


def test_popup_handles_missing_gps_accuracy() -> None:
    record = _record("no-accuracy", "Minor", "2026-01-01T10:00:00+00:00", gps_accuracy_m=None)
    popup = _popup(_markers(build_map([record]))[0])
    assert "GPS accuracy" in popup
    assert "—" in popup


def test_severity_statistics() -> None:
    records = [
        _record("a", "Minor", "2026-01-01T10:00:00+00:00"),
        _record("b", "Minor", "2026-01-01T10:00:00+00:00"),
        _record("c", "Severe", "2026-01-01T10:00:00+00:00"),
    ]
    assert severity_statistics(records) == {"Minor": 2, "Moderate": 0, "Severe": 1}


def test_accuracy_filter_and_risk_distribution() -> None:
    records = [
        _record("accurate", "Minor", "2026-01-01T10:00:00+00:00", gps_accuracy_m=5.0, risk_level="low"),
        _record("inaccurate", "Severe", "2026-01-01T10:00:00+00:00", gps_accuracy_m=80.0, risk_level="high"),
        _record("unknown", "Moderate", "2026-01-01T10:00:00+00:00", gps_accuracy_m=None, risk_level="medium"),
    ]
    filtered = filter_detections(records, list(SEVERITIES), None, None, max_gps_accuracy_m=50.0)
    assert [record["detection_id"] for record in filtered] == ["accurate"]
    assert road_risk_statistics(records) == {"low": 1, "medium": 1, "high": 1}


def test_cluster_and_density_layers() -> None:
    records = [
        _record("a", "Minor", "2026-01-01T10:00:00+00:00"),
        _record("b", "Severe", "2026-01-02T10:00:00+00:00"),
    ]
    pothole_map = build_map(records, clustered=True, show_heatmap=True)
    children = list(pothole_map._children.values())
    assert any(isinstance(child, MarkerCluster) for child in children)
    assert any(isinstance(child, HeatMap) for child in children)


def test_record_date() -> None:
    assert record_date(_record("a", "Minor", "2026-01-10T23:30:00+00:00")) == date(2026, 1, 10)
    assert record_date(_record("b", "Minor", "not-a-date")) is None


def test_render_map_uses_streamlit_folium(monkeypatch: pytest.MonkeyPatch) -> None:
    import services.pothole_map as pothole_map

    calls: list[folium.Map] = []
    monkeypatch.setattr(
        pothole_map, "st_folium", lambda map_obj, **kwargs: calls.append(map_obj)
    )
    pothole_map_obj = build_map([])
    render_map(pothole_map_obj)
    assert calls == [pothole_map_obj]


def test_database_integration(temporary_database) -> None:
    repository = temporary_database

    def event(detection_id: str, severity: str, timestamp: str, **overrides: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "detection_id": detection_id,
            "confidence": 0.75,
            "severity": severity,
            "timestamp": timestamp,
            "gps_timestamp": timestamp,
            "source_type": "webcam",
            "gps_accuracy_m": 10.0,
            "location_source": "live GPS",
            "latitude": 28.6139,
            "longitude": 77.2090,
            "road_condition": "Moderate",
            "risk_level": "medium",
            "status": "new",
        }
        payload.update(overrides)
        return payload

    first = repository.insert_detection(
        event("gps-1", "Moderate", "2026-01-10T12:00:00+00:00")
    )
    second = repository.insert_detection(
        event(
            "gps-2",
            "Severe",
            "2026-01-15T12:00:00+00:00",
            latitude=19.0760,
            longitude=72.8777,
        )
    )
    repository.insert_detection(
        event(
            "no-gps",
            "Minor",
            "2026-01-20T12:00:00+00:00",
            latitude=None,
            longitude=None,
            gps_accuracy_m=None,
            gps_timestamp=None,
            location_source="unavailable",
        )
    )

    records = repository.list_gps_detections()
    assert {record["detection_id"] for record in records} == {
        first.detection_id,
        second.detection_id,
    }
    assert all(has_valid_coordinates(record) for record in records)

    filtered = filter_detections(records, ["Severe"], date(2026, 1, 12), date(2026, 1, 20))
    assert [record["detection_id"] for record in filtered] == [second.detection_id]

    markers = _markers(build_map(records))
    assert len(markers) == 2
    severe_marker = next(
        marker
        for marker in markers
        if second.detection_id in _popup(marker)
    )
    assert severe_marker.icon.color == "red"
