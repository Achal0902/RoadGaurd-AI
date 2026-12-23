"""Phase 5 persistent notification system tests."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker
from streamlit.testing.v1 import AppTest

from app import auth
import database.connection as connection
import database.repository as repository
from app.notifications import notify_admins_new_complaint
from database.models import Base, Complaint, Notification, User
from services.admin_complaint_service import perform_admin_action
from services.complaint_service import file_complaint
from services.events import utc_now
from services.notification_service import (
    get_notifications,
    mark_notification_read,
    new_complaint_count,
    unread_count,
)

from auth_helpers import set_page, sign_in

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "app1.py"
USER_PASSWORD = "Phase5Pass123"
ADMIN_PASSWORD = "Phase5Admin123"


@pytest.fixture()
def phase5_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    engine = create_engine(
        f"sqlite:///{(tmp_path / 'phase5.db').as_posix()}",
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
    monkeypatch.setenv("AUTH_SESSION_SECRET", "phase5-test-session-secret")
    monkeypatch.setenv("ADMIN_EMAIL", "admin@phase5.test")
    monkeypatch.setenv("ADMIN_PASSWORD", ADMIN_PASSWORD)
    monkeypatch.setenv("ADMIN_NAME", "Phase Five Admin")
    monkeypatch.setenv("POTHOLE_COMPLAINT_MEDIA_DIR", str(tmp_path / "complaints"))
    auth.ensure_admin()
    user = auth.register_user(
        "Phase Five User",
        "user@phase5.test",
        "9876543210",
        USER_PASSWORD,
        "Patna",
    )
    second_user = auth.register_user(
        "Other Phase Five User",
        "other@phase5.test",
        "9876543211",
        "OtherPass123",
        "Patna",
    )
    admin = _stored_user("admin@phase5.test")
    yield SimpleNamespace(
        engine=engine,
        tmp_path=tmp_path,
        user=user,
        second_user=second_user,
        admin=admin,
    )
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
    Image.new("RGB", (64, 48), (80, 130, 200)).save(buffer, format="PNG")
    return buffer.getvalue()


def _complaint(database, session_suffix: str = "phase5") -> dict:
    timestamp = utc_now()
    record = repository.insert_detection(
        {
            "session_id": f"{session_suffix}-session",
            "confidence": 0.91,
            "severity": "Severe",
            "timestamp": timestamp,
            "source_type": "Image",
            "gps_accuracy_m": 5.0,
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
        actor=_actor(database.user),
        detection_id=record.detection_id,
        title="Severe pothole near station",
        description="A severe pothole was detected near the railway station.",
        road_name="Station Road",
        city="Patna",
        state="Bihar",
        annotated_image_bytes=_png_bytes(),
        original_media_bytes=_png_bytes(),
        allow_duplicate=True,
    )


def _count_notifications(user_id: int, notification_type: str) -> int:
    with connection.database_session() as session:
        return session.scalar(
            select(func.count())
            .select_from(Notification)
            .where(
                Notification.recipient_user_id == user_id,
                Notification.notification_type == notification_type,
            )
        )


def test_submission_notifies_admin_and_user(phase5_database) -> None:
    complaint = _complaint(phase5_database)

    assert _count_notifications(phase5_database.admin.id, "new_complaint") == 1
    assert _count_notifications(phase5_database.user.id, "complaint_submitted") == 1
    assert _count_notifications(phase5_database.second_user.id, "new_complaint") == 0

    admin_items = get_notifications(
        phase5_database.admin.id, notification_type="new_complaint"
    )
    item = admin_items[0]
    assert item["complaint_id"] == complaint["complaint_id"]
    assert item["complaint_title"] == "Severe pothole near station"
    assert item["severity"] == "Severe"
    assert item["priority"] in {"Low", "Normal", "High"}
    assert "Patna" in item["location"]
    assert item["submitted_at"]


def test_duplicate_event_key_does_not_create_second_notification(phase5_database) -> None:
    complaint = _complaint(phase5_database, "duplicate-event")
    with connection.database_session() as session:
        record = session.get(Complaint, complaint["complaint_id"])
        notify_admins_new_complaint(session, record)

    assert _count_notifications(phase5_database.admin.id, "new_complaint") == 1
    assert new_complaint_count(_actor(phase5_database.admin)) == 1


def test_mark_as_read_is_recipient_scoped(phase5_database) -> None:
    complaint = _complaint(phase5_database)
    admin_items = get_notifications(
        phase5_database.admin.id, notification_type="new_complaint"
    )
    notification_id = admin_items[0]["notification_id"]

    assert mark_notification_read(phase5_database.second_user.id, notification_id) is False
    assert unread_count(phase5_database.admin.id) == 1
    assert mark_notification_read(phase5_database.admin.id, notification_id) is True
    assert unread_count(phase5_database.admin.id) == 0
    assert new_complaint_count(_actor(phase5_database.admin)) == 0
    assert mark_notification_read(phase5_database.admin.id, notification_id) is False


def test_status_and_rejection_notifications_are_persisted(phase5_database) -> None:
    complaint = _complaint(phase5_database, "status-events")
    admin = _actor(phase5_database.admin)
    complaint_id = complaint["complaint_id"]

    perform_admin_action(actor=admin, complaint_id=complaint_id, action="review")
    verified = perform_admin_action(
        actor=admin,
        complaint_id=complaint_id,
        action="verify",
        public_status_update="Repair verified.",
    )
    assert verified["status"] == "Verified"

    assert _count_notifications(phase5_database.user.id, "status_change_verified") == 1
    status_items = get_notifications(
        phase5_database.user.id, notification_type="status_change_verified"
    )
    assert status_items[0]["complaint_id"] == complaint_id
    assert status_items[0]["severity"] == "Severe"
    assert status_items[0]["location"]

    rejected_complaint = _complaint(phase5_database, "reject-events")
    perform_admin_action(
        actor=admin,
        complaint_id=rejected_complaint["complaint_id"],
        action="review",
    )
    perform_admin_action(
        actor=admin,
        complaint_id=rejected_complaint["complaint_id"],
        action="reject",
        reason="Duplicate of an existing report.",
    )
    rejected_items = get_notifications(
        phase5_database.user.id, notification_type="status_change_rejected"
    )
    assert rejected_items
    assert "Duplicate of an existing report." in rejected_items[0]["message"]


def test_notification_center_and_admin_badge_render_real_data(phase5_database) -> None:
    _complaint(phase5_database, "ui-events")

    user_app = AppTest.from_file(str(APP_PATH), default_timeout=120)
    sign_in(
        user_app,
        email="user@phase5.test",
        full_name="Phase Five User",
        password=USER_PASSWORD,
        mobile="9876543210",
    )
    set_page(user_app, "notifications")
    user_app.run()
    assert not user_app.exception
    user_markup = "\n".join(str(element.value) for element in user_app.markdown)
    assert "Notification Center" in user_markup
    assert "Unread notifications" in user_markup
    assert "Complaint submitted successfully" in user_markup
    user_button_labels = [button.label for button in user_app.button]
    assert any("Notifications" in label for label in user_button_labels)
    assert any("1 unread" in label for label in user_button_labels)

    admin_app = AppTest.from_file(str(APP_PATH), default_timeout=120)
    sign_in(
        admin_app,
        email="admin@phase5.test",
        full_name="Phase Five Admin",
        password=ADMIN_PASSWORD,
        mobile="9876543210",
    )
    set_page(admin_app, "admin_dashboard")
    admin_app.run()
    assert not admin_app.exception
    admin_markup = "\n".join(str(element.value) for element in admin_app.markdown)
    assert "New complaint notifications" in admin_markup
    assert "Unread new complaints" in admin_markup
