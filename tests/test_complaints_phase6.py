"""Phase 6 advanced smart complaint feature tests."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from streamlit.testing.v1 import AppTest

from app import auth
import database.connection as connection
import database.repository as repository
from database.models import Base, User
from services.admin_complaint_service import perform_admin_action
from services.audit_service import get_complaint_audit_history
from services.complaint_service import (
    ComplaintServiceError,
    file_complaint,
    possible_duplicates_for_detection,
)
from services.contribution_service import get_contribution_summary
from services.duplicate_detection_service import (
    find_possible_duplicates,
    parse_candidate_ids,
)
from services.events import utc_now
from services.priority_service import calculate_priority_score
from services.public_analytics_service import get_public_analytics

from auth_helpers import set_page, sign_in

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "app1.py"
USER_PASSWORD = "Phase6Pass123"
ADMIN_PASSWORD = "Phase6Admin123"


@pytest.fixture()
def phase6_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    engine = create_engine(
        f"sqlite:///{(tmp_path / 'phase6.db').as_posix()}",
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
    monkeypatch.setenv("AUTH_SESSION_SECRET", "phase6-test-session-secret")
    monkeypatch.setenv("ADMIN_EMAIL", "admin@phase6.test")
    monkeypatch.setenv("ADMIN_PASSWORD", ADMIN_PASSWORD)
    monkeypatch.setenv("ADMIN_NAME", "Phase Six Admin")
    monkeypatch.setenv("POTHOLE_COMPLAINT_MEDIA_DIR", str(tmp_path / "complaints"))
    monkeypatch.setenv("POTHOLE_DUPLICATE_RADIUS_KM", "1.0")
    auth.ensure_admin()
    user = auth.register_user(
        "Phase Six User",
        "user@phase6.test",
        "9876543210",
        USER_PASSWORD,
        "Patna",
    )
    admin = _stored_user("admin@phase6.test")
    yield SimpleNamespace(engine=engine, tmp_path=tmp_path, user=user, admin=admin)
    engine.dispose()


def _stored_user(email: str) -> User:
    with connection.database_session() as session:
        return session.execute(select(User).where(User.email == email)).scalar_one()


def _actor(user: User) -> dict:
    return {
        "id": user.id,
        "full_name": user.full_name,
        "email": user.email,
        "role": user.role,
    }


def _png_bytes(color: tuple[int, int, int] = (40, 160, 90)) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (64, 48), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _detection(session_suffix: str, latitude: float = 25.5941):
    timestamp = utc_now()
    record = repository.insert_detection(
        {
            "session_id": f"phase6-{session_suffix}",
            "confidence": 0.95,
            "severity": "Severe",
            "timestamp": timestamp,
            "source_type": "Image",
            "gps_accuracy_m": 5.0,
            "gps_timestamp": timestamp,
            "location_source": "Browser GPS",
            "latitude": latitude,
            "longitude": 85.1376,
            "location_verified": True,
            "bbox": (10.0, 20.0, 50.0, 60.0),
            "road_condition": "Poor",
            "risk_level": "high",
            "status": "new",
            "object_class": "pothole",
            "bbox_x1": 10.0,
            "bbox_y1": 20.0,
            "bbox_x2": 50.0,
            "bbox_y2": 60.0,
            "frame_number": 1,
            "image_width": 640,
            "image_height": 480,
            "original_filename": "road.png",
            "video_timestamp_sec": None,
            "recommended_speed_kmh": 20,
            "original_image_reference": "road.png",
            "annotated_image_reference": None,
            "annotated_video_reference": None,
        }
    )
    result = repository.get_detection(record.detection_id)
    assert result is not None
    return result


def _complaint(
    phase6_database,
    session_suffix: str,
    *,
    latitude: float = 25.5941,
    city: str = "Patna",
    allow_duplicate: bool = True,
) -> dict:
    detection = _detection(session_suffix, latitude)
    return file_complaint(
        actor=_actor(phase6_database.user),
        detection_id=detection["detection_id"],
        title=f"Pothole complaint {session_suffix}",
        description=f"A severe pothole was detected in {city}.",
        road_name="Station Road",
        city=city,
        state="Bihar",
        annotated_image_bytes=_png_bytes(),
        original_media_bytes=_png_bytes((30, 60, 120)),
        allow_duplicate=allow_duplicate,
    )


def _advance_to_verified(phase6_database, complaint_id: str) -> dict:
    admin = _actor(phase6_database.admin)
    perform_admin_action(actor=admin, complaint_id=complaint_id, action="review")
    return perform_admin_action(actor=admin, complaint_id=complaint_id, action="verify")


def test_possible_duplicates_are_shown_but_never_auto_rejected(phase6_database) -> None:
    first = _complaint(phase6_database, "first", allow_duplicate=False)
    duplicate = _detection("nearby", 25.5942)
    candidates = possible_duplicates_for_detection(
        duplicate, road_name="Station Road", city="Patna"
    )
    assert [item["complaint_id"] for item in candidates] == [first["complaint_id"]]
    assert candidates[0]["status"] == "Pending Review"

    with pytest.raises(ComplaintServiceError, match="Possible duplicate"):
        file_complaint(
            actor=_actor(phase6_database.user),
            detection_id=duplicate["detection_id"],
            title="Nearby pothole",
            description="This may be the same pothole.",
            road_name="Station Road",
            city="Patna",
            annotated_image_bytes=_png_bytes(),
        )

    second = file_complaint(
        actor=_actor(phase6_database.user),
        detection_id=duplicate["detection_id"],
        title="Separate nearby pothole",
        description="This is a genuinely different pothole.",
        road_name="Station Road",
        city="Patna",
        annotated_image_bytes=_png_bytes(),
        allow_duplicate=True,
    )
    assert parse_candidate_ids(second["duplicate_candidate_ids"]) == [
        first["complaint_id"]
    ]

    with connection.database_session() as session:
        stored = session.get(type(_stored_user("user@phase6.test")), phase6_database.user.id)
        assert stored is not None
        nearby = find_possible_duplicates(
            session, latitude=25.5941, longitude=85.1376, radius_km=1.0
        )
        assert len(nearby) == 2


def test_rule_based_priority_scoring_and_persistence(phase6_database) -> None:
    high = calculate_priority_score(
        None,  # session is unused by this direct calculation
        severity="Severe",
        confidence=0.95,
        pothole_count=5,
        verified_report_count=3,
        location_verified=True,
        gps_accuracy_m=5.0,
    )
    assert high["score"] == 100
    assert high["label"] == "High Priority"
    assert high["stored_priority"] == "High"
    assert high["is_rule_based"] is True

    medium = calculate_priority_score(
        None,
        severity="Moderate",
        confidence=0.80,
        pothole_count=2,
        verified_report_count=1,
        location_verified=False,
        gps_accuracy_m=None,
        road_name="Station Road",
    )
    assert medium["score"] == 52
    assert medium["label"] == "Medium Priority"
    assert medium["stored_priority"] == "Normal"

    low = calculate_priority_score(
        None,
        severity="Minor",
        confidence=0.10,
        pothole_count=1,
        verified_report_count=0,
        location_verified=False,
        gps_accuracy_m=None,
    )
    assert low["label"] == "Low Priority"

    stored_complaint = _complaint(phase6_database, "priority")
    assert stored_complaint["priority"] == "High"
    assert stored_complaint["priority_score"] == 70
    assert stored_complaint["reported_pothole_count"] == 1
    assert "Rule-based" in stored_complaint["priority_breakdown"] or "rule" in stored_complaint["priority_breakdown"].lower()


def test_resolution_evidence_and_repair_details_are_persisted(phase6_database) -> None:
    complaint = _complaint(phase6_database, "repair")
    complaint_id = complaint["complaint_id"]
    assert complaint["original_evidence_path"]

    admin = _actor(phase6_database.admin)
    perform_admin_action(actor=admin, complaint_id=complaint_id, action="review")
    perform_admin_action(actor=admin, complaint_id=complaint_id, action="verify")
    perform_admin_action(actor=admin, complaint_id=complaint_id, action="start_progress")
    resolved = perform_admin_action(
        actor=admin,
        complaint_id=complaint_id,
        action="resolve",
        repair_image_bytes=_png_bytes((10, 200, 90)),
        internal_remarks="Repair checked on site after resurfacing.",
        public_status_update="Pothole repaired and verified.",
    )

    assert resolved["status"] == "Resolved"
    assert Path(resolved["after_repair_image_path"]).is_file()
    assert resolved["repair_completed_at"]
    assert resolved["repair_remarks"] == "Repair checked on site after resurfacing."

    app = AppTest.from_file(str(APP_PATH), default_timeout=120)
    sign_in(
        app,
        email="admin@phase6.test",
        full_name="Phase Six Admin",
        password=ADMIN_PASSWORD,
        mobile="9876543210",
    )
    set_page(app, "admin_dashboard")
    app.query_params["complaint_id"] = complaint_id
    app.run()
    assert not app.exception
    markup = "\n".join(str(element.value) for element in app.markdown)
    assert "Repair verification" in markup
    assert "Repair completion date" in markup
    assert "Complaint audit history" in markup


def test_contribution_points_badges_and_no_points_for_rejected_reports(phase6_database) -> None:
    valid = _complaint(phase6_database, "valid")
    _advance_to_verified(phase6_database, valid["complaint_id"])
    after_verify = get_contribution_summary(phase6_database.user.id)
    assert after_verify["total_points"] == 10
    assert "Road Safety Contributor" in after_verify["badges"]
    assert after_verify["history"][0]["points"] == 10

    perform_admin_action(
        actor=_actor(phase6_database.admin),
        complaint_id=valid["complaint_id"],
        action="start_progress",
    )
    perform_admin_action(
        actor=_actor(phase6_database.admin),
        complaint_id=valid["complaint_id"],
        action="resolve",
    )
    after_resolve = get_contribution_summary(phase6_database.user.id)
    assert after_resolve["total_points"] == 30
    assert len(after_resolve["history"]) == 2

    rejected = _complaint(phase6_database, "rejected", city="Bhagalpur")
    admin = _actor(phase6_database.admin)
    perform_admin_action(actor=admin, complaint_id=rejected["complaint_id"], action="review")
    perform_admin_action(
        actor=admin,
        complaint_id=rejected["complaint_id"],
        action="reject",
        reason="No pothole found at inspection.",
    )
    final = get_contribution_summary(phase6_database.user.id)
    assert final["total_points"] == 30
    assert all(item["complaint_id"] != rejected["complaint_id"] for item in final["history"])


def test_public_analytics_are_aggregate_only(phase6_database) -> None:
    complaint = _complaint(phase6_database, "analytics")
    _advance_to_verified(phase6_database, complaint["complaint_id"])
    perform_admin_action(
        actor=_actor(phase6_database.admin),
        complaint_id=complaint["complaint_id"],
        action="start_progress",
    )
    perform_admin_action(
        actor=_actor(phase6_database.admin),
        complaint_id=complaint["complaint_id"],
        action="resolve",
    )
    pending = _complaint(phase6_database, "analytics-pending", city="Bhagalpur")
    assert pending["complaint_id"]

    analytics = get_public_analytics()
    assert analytics["total_complaints"] == 2
    assert analytics["verified_complaints"] == 1
    assert analytics["resolved_complaints"] == 1
    assert analytics["pending_complaints"] == 1
    assert analytics["high_priority_areas"]["Patna"] == 1
    assert analytics["monthly_trends"]
    assert "user_email" not in analytics
    assert "user_mobile" not in analytics

    app = AppTest.from_file(str(APP_PATH), default_timeout=120)
    set_page(app, "public_analytics")
    app.run()
    assert not app.exception
    markup = "\n".join(str(element.value) for element in app.markdown)
    assert "Public Road Safety Analytics" in markup
    assert "user@phase6.test" not in markup
    assert "9876543210" not in markup


def test_audit_history_records_actor_timestamp_and_important_actions(phase6_database) -> None:
    complaint = _complaint(phase6_database, "audit")
    complaint_id = complaint["complaint_id"]
    admin = _actor(phase6_database.admin)
    perform_admin_action(actor=admin, complaint_id=complaint_id, action="review")
    perform_admin_action(actor=admin, complaint_id=complaint_id, action="verify")
    perform_admin_action(actor=admin, complaint_id=complaint_id, action="start_progress")
    perform_admin_action(
        actor=admin,
        complaint_id=complaint_id,
        action="resolve",
        repair_image_bytes=_png_bytes((20, 90, 200)),
        internal_remarks="Audit trail repair remarks.",
    )

    history = get_complaint_audit_history(complaint_id)
    actions = [item["action"] for item in history]
    assert actions[0] == "complaint.created"
    assert {
        "complaint.review", "complaint.verify", "complaint.resolve"
    }.issubset(actions)
    assert all(item["actor_id"] > 0 for item in history)
    assert all(item["timestamp"] for item in history)
    created = history[0]
    assert created["actor_id"] == phase6_database.user.id
    resolve_event = next(item for item in history if item["action"] == "complaint.resolve")
    assert "Audit trail repair remarks." in resolve_event["details"]
    assert "repair_evidence_path" in resolve_event["details"]
