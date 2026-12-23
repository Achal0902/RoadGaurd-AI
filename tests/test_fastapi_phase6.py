"""FastAPI integration tests for RoadGuard backend."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.models import Base


@pytest.fixture()
def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import database.connection as connection
    import database.repository as repository

    engine = create_engine(
        f"sqlite:///{(tmp_path / 'api_phase6.db').as_posix()}",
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

    from backend.main import app
    with TestClient(app) as client:
        yield client


def test_health(api_client: TestClient) -> None:
    response = api_client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_gps_status_and_location(api_client: TestClient) -> None:
    status_response = api_client.get("/api/gps/status")
    assert status_response.status_code == 200
    assert status_response.json()["available"] is False

    location_response = api_client.post(
        "/api/gps/location",
        json={
            "latitude": 23.0225,
            "longitude": 72.5714,
            "accuracy_m": 8.0,
            "timestamp": "2026-11-20T08:00:00Z",
            "source": "Browser GPS",
        },
    )
    assert location_response.status_code == 200
    body = location_response.json()
    assert body["available"] is True
    assert body["latitude"] == 23.0225
    assert body["longitude"] == 72.5714


def test_gps_rejects_invalid_coordinates(api_client: TestClient) -> None:
    response = api_client.post(
        "/api/gps/location",
        json={"latitude": 91, "longitude": 72, "accuracy_m": 5},
    )
    assert response.status_code == 422


def test_create_get_list_history_map_and_analytics(api_client: TestClient) -> None:
    payload = {
        "session_id": "api-session",
        "latitude": 23.0225,
        "longitude": 72.5714,
        "gps_accuracy_m": 8.0,
        "gps_timestamp": "2026-11-20T08:00:00Z",
        "location_source": "Browser GPS",
        "location_verified": True,
        "severity": "Severe",
        "confidence": 0.94,
        "timestamp": "2026-11-20T08:00:01Z",
        "source_type": "Webcam",
        "frame_number": 10,
        "image_width": 640,
        "image_height": 480,
        "bbox": [100, 120, 300, 350],
        "road_condition": "Poor",
        "risk_level": "high",
        "recommended_speed_kmh": 20,
    }
    created = api_client.post("/api/detections", json=payload)
    assert created.status_code == 201
    detection_id = created.json()["detection_id"]

    fetched = api_client.get(f"/api/detections/{detection_id}")
    assert fetched.status_code == 200
    assert fetched.json()["detection_id"] == detection_id
    assert fetched.json()["latitude"] == 23.0225

    listed = api_client.get("/api/detections")
    assert listed.status_code == 200
    assert listed.json()["count"] == 1

    history = api_client.get("/api/detections/history")
    assert history.status_code == 200
    assert history.json()["count"] == 1

    mapped = api_client.get("/api/map/potholes")
    assert mapped.status_code == 200
    assert mapped.json()["count"] == 1

    analytics = api_client.get("/api/analytics/summary")
    assert analytics.status_code == 200
    body = analytics.json()
    assert body["total_detections"] == 1
    assert body["severe"] == 1
    assert body["gps_tagged"] == 1


def test_missing_and_invalid_detection(api_client: TestClient) -> None:
    missing = api_client.get("/api/detections/not-found")
    assert missing.status_code == 404

    invalid = api_client.post(
        "/api/detections",
        json={
            "latitude": None,
            "longitude": None,
            "gps_accuracy_m": 5,
            "severity": "Minor",
            "confidence": 1.2,
            "source_type": "Image",
            "road_condition": "Good",
            "risk_level": "low",
        },
    )
    assert invalid.status_code == 422
