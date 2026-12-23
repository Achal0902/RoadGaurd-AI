"""Phase 4 admin dashboard and complaint workflow tests."""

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
from database.models import AuditLog, Base, Complaint, Notification, User
from services.admin_complaint_service import (
    AdminAuthorizationError,
    AdminComplaintError,
    create_admin_with_audit,
    get_admin_overview,
    get_admin_statistics,
    perform_admin_action,
    search_admin_complaints,
)
from services.complaint_service import file_complaint
from services.events import utc_now

from auth_helpers import set_page, sign_in

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "app1.py"
USER_PASSWORD = "Phase4Pass123"
ADMIN_PASSWORD = "AdminPass123"


@pytest.fixture()
def phase4_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    engine = create_engine(
        f"sqlite:///{(tmp_path / 'phase4.db').as_posix()}",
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
    monkeypatch.setenv("AUTH_SESSION_SECRET", "phase4-test-session-secret")
    monkeypatch.setenv("ADMIN_EMAIL", "admin@phase4.test")
    monkeypatch.setenv("ADMIN_PASSWORD", ADMIN_PASSWORD)
    monkeypatch.setenv("ADMIN_NAME", "Phase Four Admin")
    monkeypatch.setenv("POTHOLE_COMPLAINT_MEDIA_DIR", str(tmp_path / "complaints"))
    auth.ensure_admin()
    user = auth.register_user(
        "Phase Four User",
        "user@phase4.test",
        "9876543210",
        USER_PASSWORD,
        "Patna",
    )
    admin = _stored_user("admin@phase4.test")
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


def _png_bytes() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (64, 48), (40, 160, 90)).save(buffer, format="PNG")
    return buffer.getvalue()


def _complaint(
    phase4_database,
    *,
    severity: str = "Severe",
    city: str = "Patna",
    session_id: str = "phase4-session",
) -> dict:
    timestamp = utc_now()
    record = repository.insert_detection(
        {
            "session_id": session_id,
            "confidence": 0.88,
            "severity": severity,
            "timestamp": timestamp,
            "source_type": "Image",
            "gps_accuracy_m": 6.0,
            "gps_timestamp": timestamp,
            "location_source": "Browser GPS",
            "latitude": 25.5941,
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
    return file_complaint(
        actor=_actor(phase4_database.user),
        detection_id=record.detection_id,
        title=f"{severity} pothole in {city}",
        description=f"AI detected {severity.lower()} pothole in {city}.",
        road_name="Station Road",
        city=city,
        state="Bihar",
        annotated_image_bytes=_png_bytes(),
        original_media_bytes=_png_bytes(),
    )


def test_overview_and_filters_use_real_database_values(phase4_database) -> None:
    first = _complaint(phase4_database, severity="Severe", city="Patna")
    second = _complaint(phase4_database, severity="Minor", city="Bhagalpur", session_id="phase4-session-2")
    perform_admin_action(
        actor=_actor(phase4_database.admin),
        complaint_id=first["complaint_id"],
        action="review",
    )

    overview = get_admin_overview()
    assert overview["total"] == 2
    assert overview["new"] == 2
    assert overview["pending_review"] == 1
    assert overview["under_review"] == 1

    assert len(search_admin_complaints(status="Under Review")) == 1
    assert len(search_admin_complaints(severity="Minor")) == 1
    assert len(search_admin_complaints(city="pat")) == 1
    assert len(search_admin_complaints(complaint_id=second["complaint_id"][:8])) == 1


def test_workflow_transitions_reason_audit_and_notifications(phase4_database) -> None:
    complaint = _complaint(phase4_database)
    admin = _actor(phase4_database.admin)
    complaint_id = complaint["complaint_id"]

    with pytest.raises(AdminComplaintError):
        perform_admin_action(actor=admin, complaint_id=complaint_id, action="verify")

    with pytest.raises(AdminComplaintError):
        perform_admin_action(actor=admin, complaint_id=complaint_id, action="reject")

    states = []
    for action in ("review", "verify", "start_progress"):
        states.append(
            perform_admin_action(actor=admin, complaint_id=complaint_id, action=action)["status"]
        )
    assert states == ["Under Review", "Verified", "In Progress"]

    with pytest.raises(AdminComplaintError):
        perform_admin_action(actor=admin, complaint_id=complaint_id, action="verify")

    repaired = perform_admin_action(
        actor=admin,
        complaint_id=complaint_id,
        action="resolve",
        internal_remarks="Repair checked on site.",
        public_status_update="Repair completed and verified.",
        repair_image_bytes=_png_bytes(),
    )
    assert repaired["status"] == "Resolved"
    assert repaired["internal_remarks"] == "Repair checked on site."
    assert repaired["public_status_update"] == "Repair completed and verified."
    assert repaired["after_repair_image_path"] and Path(repaired["after_repair_image_path"]).is_file()

    with connection.database_session() as session:
        logs = session.scalars(
            select(AuditLog).where(AuditLog.complaint_id == complaint_id)
        ).all()
        actions = {log.action for log in logs}
        assert {
            "complaint.review",
            "complaint.verify",
            "complaint.start_progress",
            "complaint.resolve",
        }.issubset(actions)
        assert "complaint.created" in actions
        assert all(
            log.admin_id in {phase4_database.admin.id, phase4_database.user.id}
            for log in logs
        )
        notifications = session.scalars(
            select(Notification).where(Notification.complaint_id == complaint_id)
        ).all()
        assert any(item.notification_type == "status_change_resolved" for item in notifications)


def test_rejection_requires_reason_and_is_recorded(phase4_database) -> None:
    complaint = _complaint(phase4_database)
    admin = _actor(phase4_database.admin)
    with pytest.raises(AdminComplaintError):
        perform_admin_action(
            actor=admin,
            complaint_id=complaint["complaint_id"],
            action="reject",
            reason=" ",
        )

    rejected = perform_admin_action(
        actor=admin,
        complaint_id=complaint["complaint_id"],
        action="reject",
        reason="No pothole found at the reported location.",
    )
    assert rejected["status"] == "Rejected"
    assert rejected["rejection_reason"] == "No pothole found at the reported location."
    assert rejected["reviewed_by"] == phase4_database.admin.id
    with pytest.raises(AdminComplaintError):
        perform_admin_action(
            actor=admin,
            complaint_id=complaint["complaint_id"],
            action="review",
        )


def test_public_update_and_non_admin_action_enforcement(phase4_database) -> None:
    complaint = _complaint(phase4_database)
    with pytest.raises(AdminAuthorizationError):
        perform_admin_action(
            actor=_actor(phase4_database.user),
            complaint_id=complaint["complaint_id"],
            action="review",
        )

    updated = perform_admin_action(
        actor=_actor(phase4_database.admin),
        complaint_id=complaint["complaint_id"],
        action="update",
        public_status_update="Field inspection scheduled for tomorrow.",
        internal_remarks="Assigned to municipal crew.",
    )
    assert updated["status"] == "Pending Review"
    assert updated["public_status_update"] == "Field inspection scheduled for tomorrow."
    with connection.database_session() as session:
        notification = session.scalar(
            select(Notification).where(Notification.notification_type == "status_update")
        )
        assert notification is not None
        log = session.scalar(select(AuditLog).where(AuditLog.action == "complaint.update"))
        assert log is not None and log.admin_id == phase4_database.admin.id


def test_analytics_use_actual_records(phase4_database) -> None:
    first = _complaint(phase4_database, severity="Severe", city="Patna")
    _complaint(phase4_database, severity="Minor", city="Bhagalpur", session_id="phase4-session-2")
    perform_admin_action(
        actor=_actor(phase4_database.admin),
        complaint_id=first["complaint_id"],
        action="review",
    )
    perform_admin_action(
        actor=_actor(phase4_database.admin),
        complaint_id=first["complaint_id"],
        action="verify",
    )
    perform_admin_action(
        actor=_actor(phase4_database.admin),
        complaint_id=first["complaint_id"],
        action="start_progress",
    )
    perform_admin_action(
        actor=_actor(phase4_database.admin),
        complaint_id=first["complaint_id"],
        action="resolve",
    )

    stats = get_admin_statistics()
    assert stats["severity"] == {"Severe": 1, "Minor": 1}
    assert stats["status"]["Resolved"] == 1
    assert stats["status"]["Pending Review"] == 1
    assert stats["city"] == {"Patna": 1, "Bhagalpur": 1}
    assert stats["resolved_vs_pending"] == {"Resolved": 1, "Pending": 1}
    assert stats["monthly"]


def test_admin_dashboard_ui_shows_management_and_detail(phase4_database) -> None:
    complaint = _complaint(phase4_database)
    app = AppTest.from_file(str(APP_PATH), default_timeout=120)
    set_page(app, "admin_dashboard")
    sign_in(
        app,
        email="admin@phase4.test",
        full_name="Phase Four Admin",
        password=ADMIN_PASSWORD,
    )
    app.run()

    assert not app.exception
    markdown = "\n".join(item.value for item in app.markdown)
    assert "Admin Dashboard" in markdown
    assert "Complaint management" in markdown
    assert "Admin analytics" in markdown
    assert "Create administrator" in markdown
    assert any(button.label == "Open Complaint Details" for button in app.button)

    next(button for button in app.button if button.label == "Open Complaint Details").click()
    app.run()
    assert not app.exception
    markdown = "\n".join(item.value for item in app.markdown)
    assert complaint["complaint_id"] in markdown
    assert "Admin actions" in markdown
    assert any(button.label == "Apply Action" for button in app.button)


def test_admin_creation_is_audited_and_role_protected(phase4_database) -> None:
    with pytest.raises(AdminAuthorizationError):
        create_admin_with_audit(
            _actor(phase4_database.user),
            full_name="Fake Admin",
            email="fake@phase4.test",
            mobile="9999999999",
            password="FakePass123",
        )

    created = create_admin_with_audit(
        _actor(phase4_database.admin),
        full_name="Second Admin",
        email="second@phase4.test",
        mobile="8888888888",
        password="SecondPass123",
    )
    assert created.role == "ADMIN"
    with connection.database_session() as session:
        log = session.scalar(select(AuditLog).where(AuditLog.action == "admin.created"))
        assert log is not None
        assert log.admin_id == phase4_database.admin.id
        assert "second@phase4.test" in (log.details or "")
        assert session.scalar(select(User).where(User.email == "fake@phase4.test")) is None
