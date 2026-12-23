"""Phase 3 complaint submission tests."""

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
from database.models import Base, Complaint, Notification, PotholeDetection, User
from services.complaint_service import (
    ComplaintAuthorizationError,
    ComplaintServiceError,
    file_complaint,
)
from services.events import utc_now

from app.ui.components import NAV_PAGE_STATE_KEY
from auth_helpers import set_page, sign_in

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "app1.py"
USER_PASSWORD = "Phase3Pass123"
ADMIN_PASSWORD = "AdminPass123"


@pytest.fixture()
def phase3_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    engine = create_engine(
        f"sqlite:///{(tmp_path / 'phase3.db').as_posix()}",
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
    monkeypatch.setenv("AUTH_SESSION_SECRET", "phase3-test-session-secret")
    monkeypatch.setenv("ADMIN_EMAIL", "admin@phase3.test")
    monkeypatch.setenv("ADMIN_PASSWORD", ADMIN_PASSWORD)
    monkeypatch.setenv("ADMIN_NAME", "Phase Three Admin")
    monkeypatch.setenv("POTHOLE_COMPLAINT_MEDIA_DIR", str(tmp_path / "complaints"))
    auth.ensure_admin()
    user = auth.register_user(
        "Phase Three User",
        "user@phase3.test",
        "9876543210",
        USER_PASSWORD,
        "Patna",
    )
    admin = _stored_user("admin@phase3.test")
    yield SimpleNamespace(
        engine=engine,
        tmp_path=tmp_path,
        user=user,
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
    Image.new("RGB", (64, 48), (220, 40, 40)).save(buffer, format="PNG")
    return buffer.getvalue()


def _detection(session_id: str = "phase3-session") -> dict:
    timestamp = utc_now()
    record = repository.insert_detection(
        {
            "session_id": session_id,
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
    detection = repository.get_detection(record.detection_id)
    assert detection is not None
    return detection


def _set_value(app: AppTest, label: str, value: str) -> None:
    for widget in [*app.text_input, *app.text_area]:
        if widget.label == label:
            widget.set_value(value)
            return
    raise AssertionError(f"Widget not found: {label}")


def test_file_complaint_saves_evidence_and_notifies_admins(phase3_database) -> None:
    detection = _detection()
    complaint = file_complaint(
        actor=_actor(phase3_database.user),
        detection_id=detection["detection_id"],
        title="Severe pothole on station road",
        description="Detected by AI with severe road damage.",
        road_name="Station Road",
        city="Patna",
        state="Bihar",
        priority="High",
        annotated_image_bytes=_png_bytes(),
    )

    assert complaint["status"] == "Pending Review"
    assert complaint["detection_id"] == detection["detection_id"]
    assert Path(complaint["evidence_path"]).is_file()
    with connection.database_session() as session:
        stored = session.get(Complaint, complaint["complaint_id"])
        assert stored is not None
        assert stored.user_id == phase3_database.user.id
        assert stored.priority == "High"
        assert session.get(PotholeDetection, detection["detection_id"]).annotated_image_reference == complaint["evidence_path"]
        notifications = session.scalars(
            select(Notification).where(Notification.complaint_id == complaint["complaint_id"])
        ).all()
        assert len(notifications) == 2
        admin_notifications = [
            item for item in notifications
            if item.recipient_user_id == phase3_database.admin.id
        ]
        assert len(admin_notifications) == 1
        assert admin_notifications[0].notification_type == "new_complaint"


def test_complaint_page_submits_real_detection(phase3_database) -> None:
    detection = _detection()
    png = _png_bytes()
    app = AppTest.from_file(str(APP_PATH), default_timeout=120)
    set_page(app, "complaints")
    sign_in(
        app,
        email="user@phase3.test",
        full_name="Phase Three User",
        password=USER_PASSWORD,
        mobile="9876543210",
    )
    app.session_state["active_image_session_id"] = detection["session_id"]
    app.session_state["studio_detection_ids"] = [detection["detection_id"]]
    app.session_state["studio_result"] = {
        "source_type": "Image",
        "filename": "road.png",
        "counts": {"total": 1, "minor": 0, "moderate": 0, "severe": 1},
        "analysis": None,
        "confidence_average": 0.91,
        "confidence_count": 1,
        "processing_seconds": 0.1,
        "processing_fps": 10.0,
        "frame_count": 1,
        "original_media": png,
        "original_media_type": "image",
        "annotated_image": png,
        "annotated_filename": "road-annotated.png",
        "detection_ids": [detection["detection_id"]],
    }
    app.run()

    assert not app.exception
    assert any("File a Complaint" in item.value for item in app.markdown)
    assert any(button.label == "Submit Complaint" for button in app.button)

    _set_value(app, "Complaint title", "AI-verified severe pothole")
    _set_value(app, "Complaint details", "Submission generated from the saved AI detection.")
    _set_value(app, "Road / area", "Station Road")
    _set_value(app, "City", "Patna")
    _set_value(app, "State", "Bihar")
    next(button for button in app.button if button.label == "Submit Complaint").click()
    app.run()

    assert not app.exception
    with connection.database_session() as session:
        complaint = session.scalar(select(Complaint).where(Complaint.user_id == phase3_database.user.id))
        assert complaint is not None
        assert complaint.title == "AI-verified severe pothole"
        assert complaint.city == "Patna"
        assert complaint.status == "Pending Review"
        assert complaint.evidence_path and Path(complaint.evidence_path).is_file()


def test_complaint_page_requires_user_and_real_detection(phase3_database) -> None:
    anonymous = AppTest.from_file(str(APP_PATH), default_timeout=120)
    set_page(anonymous, "complaints")
    anonymous.run()
    assert not anonymous.exception
    assert anonymous.session_state[NAV_PAGE_STATE_KEY] == "login"

    admin_app = AppTest.from_file(str(APP_PATH), default_timeout=120)
    set_page(admin_app, "complaints")
    sign_in(
        admin_app,
        email="admin@phase3.test",
        full_name="Phase Three Admin",
        password=ADMIN_PASSWORD,
    )
    admin_app.run()
    assert not admin_app.exception
    assert any("Access denied" in item.value for item in admin_app.error)
    assert not any(button.label == "Submit Complaint" for button in admin_app.button)

    with pytest.raises(ComplaintServiceError):
        file_complaint(
            actor=_actor(phase3_database.user),
            detection_id="missing-detection-id",
            title="Fake complaint",
            description="No real detection exists.",
        )
    with connection.database_session() as session:
        assert session.scalar(select(Complaint)) is None


def test_duplicate_and_foreign_session_complaints_are_rejected(phase3_database) -> None:
    detection = _detection()
    first = file_complaint(
        actor=_actor(phase3_database.user),
        detection_id=detection["detection_id"],
        title="First complaint",
        description="First valid submission.",
        annotated_image_bytes=_png_bytes(),
    )
    with pytest.raises(ComplaintServiceError):
        file_complaint(
            actor=_actor(phase3_database.user),
            detection_id=detection["detection_id"],
            title="Duplicate complaint",
            description="Duplicate submission.",
            annotated_image_bytes=_png_bytes(),
        )

    foreign = _detection("other-session")
    with pytest.raises(ComplaintAuthorizationError):
        file_complaint(
            actor=_actor(phase3_database.user),
            detection_id=foreign["detection_id"],
            title="Foreign session complaint",
            description="Detection is outside the current session.",
            annotated_image_bytes=_png_bytes(),
            allowed_session_ids=["phase3-session"],
        )

    with connection.database_session() as session:
        complaints = session.scalars(select(Complaint)).all()
        assert len(complaints) == 1
        assert complaints[0].complaint_id == first["complaint_id"]
        assert len(session.scalars(select(Notification)).all()) == 2
