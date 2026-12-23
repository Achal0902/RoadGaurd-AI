"""PHASE 3 tests for GPS-associated detection records and tracks."""

from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.models import Base
from services.gps_track import GpsTrack, parse_csv_track, parse_gpx
from services.gps_validation import validate_gps_coordinates


@pytest.fixture()
def isolated_repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import database.connection as connection
    import database.repository as repository

    engine = create_engine(
        f"sqlite:///{(tmp_path / 'gps_phase3.db').as_posix()}",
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


def _event(source: str, location_source: str, **overrides):
    event = {
        "session_id": "gps-session",
        "object_class": "pothole",
        "severity": "Moderate",
        "confidence": 0.88,
        "timestamp": "2026-11-20T08:00:00+00:00",
        "source_type": source,
        "latitude": 23.0225,
        "longitude": 72.5714,
        "gps_accuracy_m": 8.0,
        "gps_timestamp": "2026-11-20T07:59:59+00:00",
        "location_source": location_source,
        "location_verified": True,
        "bbox": (10.0, 20.0, 100.0, 110.0),
        "frame_number": 10,
        "image_width": 640,
        "image_height": 480,
        "original_filename": "road.mp4" if source == "Video" else None,
        "video_timestamp_sec": 0.4 if source == "Video" else None,
        "road_condition": "Moderate",
        "risk_level": "medium",
        "recommended_speed_kmh": 40,
        "status": "new",
    }
    event.update(overrides)
    return event


def test_browser_gps_validation() -> None:
    location = validate_gps_coordinates(23.0225, 72.5714, 8.0, 1700000000000)
    assert location.latitude == 23.0225
    assert location.longitude == 72.5714
    assert location.accuracy_m == 8.0
    for values in ((91, 72, 8, 1), (23, 181, 8, 1), (23, 72, -1, 1)):
        with pytest.raises(ValueError):
            validate_gps_coordinates(*values)


def test_manual_and_webcam_records_persist_gps(isolated_repository) -> None:
    repository = isolated_repository
    manual = repository.insert_detection(
        _event("Image", "Manually associated location")
    )
    webcam = repository.insert_detection(
        _event("Webcam", "Browser GPS")
    )
    assert manual.location_source == "Manually associated location"
    assert manual.location_verified is True
    assert webcam.location_source == "Browser GPS"
    assert webcam.gps_timestamp is not None


def test_missing_gps_is_preserved(isolated_repository) -> None:
    repository = isolated_repository
    record = repository.insert_detection(
        _event(
            "Webcam",
            "Unavailable",
            latitude=None,
            longitude=None,
            gps_accuracy_m=None,
            gps_timestamp=None,
            location_verified=False,
        )
    )
    assert record.latitude is None
    assert record.longitude is None
    assert record.gps_timestamp is None
    assert record.location_verified is False


def test_invalid_gps_is_rejected(isolated_repository) -> None:
    repository = isolated_repository
    with pytest.raises(ValueError):
        repository.insert_detection(
            _event("Image", "Manually associated location", latitude=91.0)
        )
    with pytest.raises(ValueError):
        repository.insert_detection(
            _event("Image", "Manually associated location", longitude=181.0)
        )


def test_csv_track_nearest_point_and_gap_limit() -> None:
    track = parse_csv_track(
        b"timestamp,latitude,longitude,accuracy_m\n"
        b"0,23.0,72.0,5\n"
        b"1,23.1,72.1,6\n"
        b"2,23.2,72.2,7\n"
    )
    assert isinstance(track, GpsTrack)
    assert track.location_at(1.1, 0.2).latitude == 23.1
    assert track.location_at(10.0, 1.0) is None


def test_gpx_track_nearest_point() -> None:
    track = parse_gpx(
        b"""<gpx><trk><trkseg>
        <trkpt lat="23.0" lon="72.0"><time>2026-11-20T08:00:00Z</time></trkpt>
        <trkpt lat="23.1" lon="72.1"><time>2026-11-20T08:00:01Z</time></trkpt>
        </trkseg></trk></gpx>"""
    )
    point = track.location_at(1.0, 0.1)
    assert point is not None
    assert point.latitude == 23.1
    assert point.timestamp_iso is not None
