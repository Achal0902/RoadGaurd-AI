"""Focused tests for canonical duplicate pothole report merging."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import sessionmaker
from streamlit.testing.v1 import AppTest

import database.connection as connection
import database.report_repository as report_repository
import services.duplicate_detection_service as duplicate_service
from database.complaint_repository import create_complaint
from database.models import Base, Complaint, PotholeDetection, User
from services import reporting
from services.reporting import ReportMergeError

from auth_helpers import set_page, sign_in

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "app1.py"
COORDS = (37.4219999, -122.0840575)
TIMESTAMP_MS = 1_700_000_000_000


@pytest.fixture()
def isolated_merge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    engine = create_engine(
        f"sqlite:///{(tmp_path / 'merging.db').as_posix()}",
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
    monkeypatch.setattr(report_repository, "initialize_database", lambda: None)
    monkeypatch.setattr(reporting, "__file__", str(tmp_path / "services" / "reporting.py"))
    monkeypatch.delenv("POTHOLE_REPORT_DUPLICATE_RADIUS_M", raising=False)
    monkeypatch.delenv("POTHOLE_REPORT_REVIEW_PASSWORD", raising=False)
    yield SimpleNamespace(
        engine=engine,
        session_factory=session_factory,
        tmp_path=tmp_path,
    )
    engine.dispose()


def _image_bytes() -> bytes:
    success, encoded = cv2.imencode(
        ".png", np.full((12, 12, 3), 101, dtype=np.uint8)
    )
    assert success
    return encoded.tobytes()


def _submit(**overrides):
    values = {
        "severity": "Moderate",
        "description": "Pothole near the marked crossing.",
        "location_source": "Manual",
        "latitude": COORDS[0],
        "longitude": COORDS[1],
        "gps_timestamp_ms": TIMESTAMP_MS,
    }
    values.update(overrides)
    return reporting.submit_report(**values)


def _create_user(session_factory, *, role: str = "USER") -> User:
    with session_factory() as session:
        user = User(
            full_name="Merging Test User",
            email=f"merge-{uuid4()}@example.com",
            mobile="9999999999",
            password_hash="test-hash",
            role=role,
        )
        session.add(user)
        session.flush()
        session.commit()
        session.refresh(user)
        return user


def _create_complaint(session_factory, user_id: int, canonical_report_id: str) -> str:
    with session_factory() as session:
        detection = PotholeDetection(
            detection_id=str(uuid4()),
            latitude=COORDS[0],
            longitude=COORDS[1],
            severity="Moderate",
            confidence=0.8,
            timestamp=datetime.now(timezone.utc),
            source_type="Image",
            location_source="Manual",
            location_verified=True,
            road_condition="Poor",
            risk_level="medium",
            status="new",
        )
        session.add(detection)
        session.flush()
        complaint = create_complaint(
            session,
            user_id=user_id,
            detection_id=detection.detection_id,
            session_id=None,
            title="Existing pothole complaint",
            description="Complaint that must survive report merging.",
            road_name=None,
            city=None,
            state=None,
            latitude=COORDS[0],
            longitude=COORDS[1],
            location_source="Manual",
            severity="Moderate",
            confidence=0.8,
            evidence_path="data/complaints/existing/annotated.png",
            source_type="Image",
            priority="High",
            source_report_id=canonical_report_id,
            supporting_report_ids="[]",
        )
        session.flush()
        complaint_id = complaint.complaint_id
        session.commit()
        return complaint_id


def test_first_report_is_independent(isolated_merge):
    report, candidates = _submit()

    assert candidates == []
    assert report["status"] == "Pending"
    assert report["canonical_report_id"] is None
    assert report["is_duplicate"] is False
    assert report["linked_report_count"] == 0


def test_nearby_report_links_to_earliest_canonical(isolated_merge, monkeypatch):
    monkeypatch.setenv("POTHOLE_REPORT_DUPLICATE_RADIUS_M", "40")
    first, _ = _submit()
    second, candidates = _submit(latitude=37.42201, longitude=-122.08405)

    assert candidates[0]["report_id"] == first["report_id"]
    assert second["canonical_report_id"] == first["report_id"]
    assert second["is_duplicate"] is True
    assert second["report_id"] != first["report_id"]
    assert report_repository.get_report(second["report_id"])["status"] == "Pending"


def test_multiple_duplicates_link_to_same_canonical(isolated_merge, monkeypatch):
    monkeypatch.setenv("POTHOLE_REPORT_DUPLICATE_RADIUS_M", "40")
    first, _ = _submit()
    second, _ = _submit(latitude=37.42201, longitude=-122.08405)
    third, _ = _submit(latitude=37.42202, longitude=-122.084045)

    assert second["canonical_report_id"] == first["report_id"]
    assert third["canonical_report_id"] == first["report_id"]
    evidence = reporting.get_report_evidence(first["report_id"])
    assert evidence["submission_count"] == 3
    assert evidence["linked_report_count"] == 2
    assert {item["report_id"] for item in evidence["submissions"]} == {
        first["report_id"],
        second["report_id"],
        third["report_id"],
    }


def test_original_ids_and_evidence_files_are_preserved(isolated_merge, monkeypatch):
    monkeypatch.setenv("POTHOLE_REPORT_DUPLICATE_RADIUS_M", "40")
    first_image = _image_bytes()
    second_image = _image_bytes()
    first, _ = _submit(image_bytes=first_image)
    second, _ = _submit(
        latitude=37.42201,
        longitude=-122.08405,
        image_bytes=second_image,
    )

    stored = report_repository.get_report(second["report_id"])
    assert stored["image_reference"] != first["image_reference"]
    assert first["image_reference"].endswith(f"{first['report_id']}.png")
    assert second["image_reference"].endswith(f"{second['report_id']}.png")
    assert reporting.report_image_path(first["image_reference"]).is_file()
    assert reporting.report_image_path(second["image_reference"]).is_file()
    assert first["canonical_report_id"] is None
    assert stored["canonical_report_id"] == first["report_id"]


def test_missing_or_invalid_gps_does_not_trigger_merge(isolated_merge):
    first, _ = _submit()
    without_gps, _ = _submit(
        location_source="Unavailable",
        latitude=None,
        longitude=None,
        gps_timestamp_ms=None,
    )

    assert first["canonical_report_id"] is None
    assert without_gps["canonical_report_id"] is None
    assert without_gps["is_duplicate"] is False
    with isolated_merge.session_factory() as session:
        assert duplicate_service.find_possible_report_duplicates(
            session, latitude=None, longitude=None
        ) == []
    with pytest.raises(ValueError):
        _submit(latitude=91.0, longitude=0.0)


def test_reports_outside_configured_radius_are_independent(isolated_merge, monkeypatch):
    monkeypatch.setenv("POTHOLE_REPORT_DUPLICATE_RADIUS_M", "20")
    first, _ = _submit()
    distant, candidates = _submit(longitude=COORDS[1] + 0.001)

    assert candidates == []
    assert distant["canonical_report_id"] is None
    assert distant["is_duplicate"] is False
    assert first["linked_report_count"] == 0


def test_duplicate_of_duplicate_resolves_to_canonical(isolated_merge, monkeypatch):
    monkeypatch.setenv("POTHOLE_REPORT_DUPLICATE_RADIUS_M", "40")
    first, _ = _submit()
    second, _ = _submit(latitude=37.42201, longitude=-122.08405)
    third, _ = _submit(latitude=37.42202, longitude=-122.084045)

    assert second["canonical_report_id"] == first["report_id"]
    assert third["canonical_report_id"] == first["report_id"]
    evidence = reporting.get_report_evidence(second["report_id"])
    assert evidence["canonical_report_id"] == first["report_id"]


def test_circular_relationships_are_prevented(isolated_merge, monkeypatch):
    monkeypatch.setenv("POTHOLE_REPORT_REVIEW_PASSWORD", "merge-review-secret")
    first, _ = _submit()
    second, _ = _submit(longitude=COORDS[1] + 0.001)

    reporting.merge_report_as_duplicate(
        first["report_id"],
        second["report_id"],
        "reviewer",
        "merge-review-secret",
    )
    with pytest.raises(ReportMergeError):
        reporting.merge_report_as_duplicate(
            second["report_id"],
            first["report_id"],
            "reviewer",
            "merge-review-secret",
        )
    with pytest.raises(ReportMergeError):
        reporting.merge_report_as_duplicate(
            first["report_id"],
            first["report_id"],
            "reviewer",
            "merge-review-secret",
        )


def test_existing_complaint_survives_merge_and_gains_supporting_report(
    isolated_merge, monkeypatch
):
    monkeypatch.setenv("POTHOLE_REPORT_DUPLICATE_RADIUS_M", "40")
    user = _create_user(isolated_merge.session_factory)
    first, _ = _submit(user_id=user.id)
    complaint_id = _create_complaint(isolated_merge.session_factory, user.id, first["report_id"])
    duplicate, _ = _submit(
        user_id=user.id,
        latitude=37.42201,
        longitude=-122.08405,
        image_bytes=_image_bytes(),
    )

    with isolated_merge.session_factory() as session:
        complaint = session.get(Complaint, complaint_id)
        assert complaint is not None
        assert complaint.complaint_id == complaint_id
        assert complaint.status == "Pending Review"
        assert complaint.priority == "High"
        assert complaint.evidence_path == "data/complaints/existing/annotated.png"
        assert duplicate["report_id"] in complaint.supporting_report_ids
    evidence = reporting.get_report_evidence(first["report_id"])
    assert evidence["linked_complaint"]["complaint_id"] == complaint_id
    assert duplicate["report_id"] in evidence["linked_complaint"]["supporting_report_ids"]


def test_admin_review_sees_consolidated_evidence(isolated_merge, monkeypatch):
    monkeypatch.setenv("POTHOLE_REPORT_DUPLICATE_RADIUS_M", "40")
    first, _ = _submit(image_bytes=_image_bytes())
    second, _ = _submit(
        latitude=37.42201,
        longitude=-122.08405,
        image_bytes=_image_bytes(),
    )
    evidence = reporting.get_report_evidence(first["report_id"])

    assert evidence["canonical_report_id"] == first["report_id"]
    assert evidence["submission_count"] == 2
    assert {item["report_id"] for item in evidence["submissions"]} == {
        first["report_id"],
        second["report_id"],
    }
    assert all(item["image_available"] for item in evidence["submissions"])
    assert all("yolo_detection" in item for item in evidence["submissions"])
    assert all("user_id" not in item for item in evidence["submissions"])

    monkeypatch.setenv("POTHOLE_REPORT_REVIEW_PASSWORD", "merge-review-secret")
    app = AppTest.from_file(str(APP_PATH), default_timeout=120)
    set_page(app, "reports")
    sign_in(app)
    app.run()
    assert not app.exception
    password_input = next(
        item for item in app.text_input if item.label == "Reviewer access password"
    )
    password_input.set_value("merge-review-secret")
    app.run()
    assert not app.exception
    assert any(metric.label == "Citizen submissions" for metric in app.metric)


def test_existing_status_workflow_and_rejection_propagate_to_duplicates(
    isolated_merge, monkeypatch
):
    monkeypatch.setenv("POTHOLE_REPORT_DUPLICATE_RADIUS_M", "40")
    monkeypatch.setenv("POTHOLE_REPORT_REVIEW_PASSWORD", "merge-review-secret")
    first, _ = _submit(image_bytes=_image_bytes())
    duplicate, _ = _submit(
        latitude=37.42201,
        longitude=-122.08405,
        image_bytes=_image_bytes(),
    )

    verified = reporting.review_report_status(
        first["report_id"], "Verified", "reviewer", "merge-review-secret"
    )
    assert verified["status"] == "Verified"
    assert report_repository.get_report(duplicate["report_id"])["status"] == "Verified"

    rejected = reporting.reject_report(
        first["report_id"], "reviewer", "merge-review-secret"
    )
    assert rejected["status"] == "Rejected"
    assert report_repository.get_report(duplicate["report_id"])["status"] == "Rejected"
    current_reports = report_repository.list_reports()
    assert reporting.report_risk_rows(current_reports) == []
    assert reporting.report_image_path(duplicate["image_reference"]).is_file()


def test_report_api_adds_merge_fields_without_exposing_citizen_id(
    isolated_merge, monkeypatch
):
    monkeypatch.setenv("POTHOLE_REPORT_DUPLICATE_RADIUS_M", "40")
    monkeypatch.setenv("POTHOLE_REPORT_REVIEW_PASSWORD", "merge-review-secret")
    user = _create_user(isolated_merge.session_factory)
    first, _ = _submit(user_id=user.id)
    second, _ = _submit(
        user_id=user.id,
        latitude=37.42201,
        longitude=-122.08405,
    )

    from backend.main import app

    with TestClient(app) as client:
        detail = client.get(f"/api/reports/{first['report_id']}")
        assert detail.status_code == 200
        body = detail.json()
        assert body["canonical_report_id"] is None
        assert body["linked_report_count"] == 1
        assert "user_id" not in body

        denied = client.get(f"/api/reports/{first['report_id']}/evidence")
        assert denied.status_code == 403
        evidence_response = client.get(
            f"/api/reports/{first['report_id']}/evidence",
            headers={"X-Review-Secret": "merge-review-secret"},
        )
        assert evidence_response.status_code == 200
        assert evidence_response.json()["submission_count"] == 2
        assert second["report_id"] in {
            item["report_id"] for item in evidence_response.json()["submissions"]
        }


def test_existing_database_rows_survive_schema_initialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = create_engine(
        f"sqlite:///{(tmp_path / 'legacy_reports.db').as_posix()}",
        future=True,
        connect_args={"check_same_thread": False},
    )
    legacy_columns = (
        "report_id TEXT PRIMARY KEY",
        "submitted_at DATETIME NOT NULL",
        "severity VARCHAR(20) NOT NULL",
        "description VARCHAR(2000) NOT NULL",
        "latitude FLOAT",
        "longitude FLOAT",
        "gps_accuracy_m FLOAT",
        "gps_timestamp DATETIME",
        "location_source VARCHAR(30) NOT NULL",
        "image_reference VARCHAR(500)",
        "duplicate_candidate_ids TEXT NOT NULL DEFAULT '[]'",
        "status VARCHAR(20) NOT NULL",
        "reviewed_at DATETIME",
        "reviewed_by VARCHAR(100)",
        "user_id INTEGER",
    )
    with engine.begin() as sql_connection:
        sql_connection.execute(
            text(f"CREATE TABLE pothole_reports ({', '.join(legacy_columns)})")
        )
        sql_connection.execute(
            text(
                "INSERT INTO pothole_reports (report_id, submitted_at, severity, "
                "description, location_source, status) VALUES (:report_id, :submitted_at, "
                "'Minor', 'Legacy report', 'Unavailable', 'Pending')"
            ),
            {
                "report_id": "legacy-report-1",
                "submitted_at": datetime.now(timezone.utc).isoformat(),
            },
        )
    session_factory = sessionmaker(
        bind=engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
        future=True,
    )
    monkeypatch.setattr(connection, "engine", engine)
    monkeypatch.setattr(connection, "SessionLocal", session_factory)

    connection.initialize_database()

    with engine.connect() as sql_connection:
        columns = {
            row["name"] for row in sql_connection.exec_driver_sql(
                "PRAGMA table_info(pothole_reports)"
            ).mappings()
        }
    assert {"canonical_report_id", "merged_at", "merged_by"} <= columns
    restored = report_repository.get_report("legacy-report-1")
    assert restored is not None
    assert restored["description"] == "Legacy report"
    assert restored["is_duplicate"] is False
    assert restored["duplicate_candidate_ids"] == []
    engine.dispose()
