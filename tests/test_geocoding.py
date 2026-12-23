"""Tests for reverse geocoding, throttling, and address persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.models import Base
from services.geocoding import (
    AddressDetails,
    address_from_mapping,
    deserialize_address_details,
    parse_nominatim_payload,
    reset_geocode_cache,
    reverse_geocode,
    serialize_address_details,
)
from services.gps_validation import GpsLocation, validate_gps_coordinates


NOMINATIM_SAMPLE = {
    "display_name": "12, MG Road, Indiranagar, Bengaluru, Bengaluru Urban, Karnataka, 560038, India",
    "address": {
        "house_number": "12",
        "road": "MG Road",
        "neighbourhood": "Indiranagar",
        "city": "Bengaluru",
        "district": "Bengaluru Urban",
        "state": "Karnataka",
        "country": "India",
        "postcode": "560038",
    },
}


def test_parse_nominatim_payload_maps_all_fields() -> None:
    address = parse_nominatim_payload(NOMINATIM_SAMPLE)
    assert address is not None
    assert address.full_address == NOMINATIM_SAMPLE["display_name"]
    assert address.house_number == "12"
    assert address.road == "MG Road"
    assert address.locality == "Indiranagar"
    assert address.city == "Bengaluru"
    assert address.district == "Bengaluru Urban"
    assert address.state == "Karnataka"
    assert address.country == "India"
    assert address.postcode == "560038"


def test_parse_nominatim_payload_keeps_missing_fields_empty() -> None:
    address = parse_nominatim_payload({"address": {"road": "Highway 1", "country": "India"}})
    assert address is not None
    assert address.road == "Highway 1"
    assert address.country == "India"
    assert address.full_address == "Highway 1, India"
    assert address.house_number is None
    assert address.locality is None
    assert address.city is None
    assert address.district is None
    assert address.state is None
    assert address.postcode is None
    assert parse_nominatim_payload({"error": "Unable to geocode"}) is None
    assert parse_nominatim_payload({"address": {}}) is None


def test_address_serialization_round_trip() -> None:
    address = parse_nominatim_payload(NOMINATIM_SAMPLE)
    assert address is not None
    raw = serialize_address_details(address)
    assert raw is not None
    parsed = deserialize_address_details(raw)
    assert parsed == address.populated_fields()
    assert deserialize_address_details(None) is None
    assert deserialize_address_details("not-json") is None
    assert address_from_mapping({"road": "", "city": None}) is None
    assert serialize_address_details(None) is None


def test_reverse_geocode_caches_and_throttles(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_geocode_cache()
    calls: list[str] = []

    class _Response:
        def read(self) -> bytes:
            return json.dumps(NOMINATIM_SAMPLE).encode("utf-8")

        def __enter__(self) -> "_Response":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    def fake_urlopen(request: Any, timeout: float) -> _Response:
        calls.append(request.full_url)
        return _Response()

    monkeypatch.setattr("services.geocoding.urllib.request.urlopen", fake_urlopen)
    first = reverse_geocode(23.0225, 72.5714)
    second = reverse_geocode(23.02250, 72.57140)
    assert first is not None and first.city == "Bengaluru"
    assert second == first
    assert len(calls) == 1

    nearby = reverse_geocode(23.0226, 72.5715)
    assert len(calls) == 1
    assert nearby is None

    forced = reverse_geocode(23.0225, 72.5714, force=True)
    assert forced == first
    assert len(calls) == 2


def test_reverse_geocode_failure_returns_none_without_fabricating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_geocode_cache()

    def fail_urlopen(request: Any, timeout: float) -> None:
        raise OSError("network unreachable")

    monkeypatch.setattr("services.geocoding.urllib.request.urlopen", fail_urlopen)
    assert reverse_geocode(23.0225, 72.5714) is None
    assert reverse_geocode(91.0, 200.0) is None


def test_gps_location_keeps_optional_address_compatible() -> None:
    location = validate_gps_coordinates(23.0225, 72.5714, 8.0, 1700000000000)
    assert location.address is None
    with_address = GpsLocation(
        location.latitude,
        location.longitude,
        location.accuracy_m,
        location.timestamp,
        parse_nominatim_payload(NOMINATIM_SAMPLE),
    )
    assert with_address.address is not None
    assert with_address.address.postcode == "560038"


@pytest.fixture()
def isolated_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import database.connection as connection
    import database.report_repository as report_repository
    import database.repository as repository

    engine = create_engine(
        f"sqlite:///{(tmp_path / 'geocoding.db').as_posix()}",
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
    monkeypatch.setattr(report_repository, "initialize_database", lambda: None)
    yield
    engine.dispose()


def test_address_details_persist_with_detection_and_report(isolated_database) -> None:
    from database.repository import insert_detection
    from services.reporting import submit_report

    address = parse_nominatim_payload(NOMINATIM_SAMPLE)
    assert address is not None
    detection = insert_detection(
        {
            "session_id": "geo-session",
            "severity": "Moderate",
            "confidence": 0.88,
            "timestamp": "2026-11-20T08:00:00+00:00",
            "source_type": "Image",
            "latitude": 23.0225,
            "longitude": 72.5714,
            "gps_accuracy_m": 8.0,
            "gps_timestamp": "2026-11-20T07:59:59+00:00",
            "location_source": "Browser GPS",
            "location_verified": True,
            "road_condition": "Moderate",
            "risk_level": "medium",
            "address_details": address,
        }
    )
    from database.repository import get_detection

    stored = get_detection(detection.detection_id)
    assert stored is not None
    assert stored["address_details"] == address.populated_fields()

    report, _ = submit_report(
        severity="Moderate",
        description="Pothole near MG Road",
        location_source="Browser GPS",
        latitude=23.0225,
        longitude=72.5714,
        gps_accuracy_m=8.0,
        gps_timestamp_ms=1700000000000,
        address_details=address,
    )
    assert report["address_details"] == address.populated_fields()


def test_location_component_receives_address_and_status_states(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from streamlit.testing.v1 import AppTest

    import services.gps as gps_service

    address = parse_nominatim_payload(NOMINATIM_SAMPLE)
    assert address is not None
    captured: dict[str, Any] = {}

    def fake_component(**kwargs: Any):
        captured.update(kwargs["data"])
        return SimpleNamespace(fix=None)

    monkeypatch.setattr(gps_service, "_COMPONENT", fake_component)
    monkeypatch.setattr(gps_service, "reverse_geocode", lambda *args, **kwargs: address)

    script = tmp_path / "gps_probe.py"
    script.write_text(
        "import streamlit as st\n"
        "import services.gps as gps_service\n"
        "st.session_state['gps_capture'] = {\n"
        "    'fix': {'latitude': 23.0225, 'longitude': 72.5714, "
        "'accuracy_m': 8.0, 'timestamp_ms': 1700000000000, 'refresh': True}\n"
        "}\n"
        "location = gps_service.capture_gps_location()\n",
        encoding="utf-8",
    )
    app = AppTest.from_file(str(script)).run()
    assert not app.exception
    assert captured["status"] == "success"
    assert captured["address"] == address.to_dict()
    assert captured["coords"]["latitude"] == 23.0225
    assert app.session_state["gps_capture"] is not None

    monkeypatch.setattr(gps_service, "reverse_geocode", lambda *args, **kwargs: None)
    app = AppTest.from_file(str(script)).run()
    assert not app.exception
    assert captured["status"] == "address_unavailable"
    assert captured["address"] is None
    assert any("Unable to retrieve address." in item.value for item in app.warning)

    monkeypatch.setattr(
        gps_service,
        "reverse_geocode",
        lambda *args, **kwargs: pytest.fail("must not geocode on permission denial"),
    )
    denial_script = tmp_path / "gps_denied.py"
    denial_script.write_text(
        "import streamlit as st\n"
        "import services.gps as gps_service\n"
        "st.session_state['gps_capture'] = {\n"
        "    'status': {'status': 'permission_denied', "
        "'message': 'Location permission denied.'}\n"
        "}\n"
        "gps_service.capture_gps_location()\n",
        encoding="utf-8",
    )
    app = AppTest.from_file(str(denial_script)).run()
    assert not app.exception
    assert captured["status"] == "permission_denied"
    assert any("Location permission denied." in item.value for item in app.error)


def test_stale_error_status_does_not_block_newer_fix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from streamlit.testing.v1 import AppTest

    import services.gps as gps_service

    address = parse_nominatim_payload(NOMINATIM_SAMPLE)
    assert address is not None
    captured: dict[str, Any] = {}

    def fake_component(**kwargs: Any):
        captured.update(kwargs["data"])
        return SimpleNamespace(fix=None)

    monkeypatch.setattr(gps_service, "_COMPONENT", fake_component)
    monkeypatch.setattr(gps_service, "reverse_geocode", lambda *args, **kwargs: address)

    script = tmp_path / "gps_retry.py"
    script.write_text(
        "import streamlit as st\n"
        "import services.gps as gps_service\n"
        "st.session_state['gps_capture'] = {\n"
        "    'status': {'status': 'permission_denied', "
        "'message': 'Location permission denied.', 'sent_at_ms': 1000},\n"
        "    'fix': {'latitude': 23.0225, 'longitude': 72.5714, "
        "'accuracy_m': 8.0, 'timestamp_ms': 1700000000000, "
        "'refresh': True, 'sent_at_ms': 2000}\n"
        "}\n"
        "gps_service.capture_gps_location()\n",
        encoding="utf-8",
    )
    app = AppTest.from_file(str(script)).run()
    assert not app.exception
    assert captured["status"] == "success"
    assert captured["address"] == address.to_dict()

    monkeypatch.setattr(gps_service, "reverse_geocode", lambda *args, **kwargs: None)
    later_error = tmp_path / "gps_later_error.py"
    later_error.write_text(
        "import streamlit as st\n"
        "import services.gps as gps_service\n"
        "st.session_state['gps_capture'] = {\n"
        "    'fix': {'latitude': 23.0225, 'longitude': 72.5714, "
        "'accuracy_m': 8.0, 'timestamp_ms': 1700000000000, "
        "'refresh': True, 'sent_at_ms': 2000},\n"
        "    'status': {'status': 'error', 'message': 'Location unavailable.', "
        "'sent_at_ms': 3000}\n"
        "}\n"
        "st.session_state['gps_capture_last_view'] = {\n"
        "    'coords': {'latitude': 23.0225, 'longitude': 72.5714, "
        "'accuracy_m': 8.0, 'timestamp': '2023-11-14T22:13:20+00:00'},\n"
        f"    'address': {address.to_dict()!r}\n"
        "}\n"
        "gps_service.capture_gps_location()\n",
        encoding="utf-8",
    )
    app = AppTest.from_file(str(later_error)).run()
    assert not app.exception
    assert captured["status"] == "error"
    assert captured["address"] == address.to_dict()
    assert any("Location unavailable." in item.value for item in app.error)
