from __future__ import annotations

from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import cv2
import numpy as np
import pytest
import streamlit as st
from PIL import Image
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker
from streamlit.testing.v1 import AppTest

from app import auth
from app import email as email_module
from app.detection import Detection, run_analysis
import database.connection as connection
import database.repository as repository
from database.complaint_repository import get_complaint_detail
from database.models import AuditLog, Base, Complaint, Notification, PotholeDetection, User
from services.admin_complaint_service import AdminAuthorizationError, perform_admin_action
from services.complaint_evidence import save_complaint_evidence
from services.complaint_service import (
    ComplaintServiceError,
    file_complaint,
    get_user_complaint_detail,
    list_user_complaints,
    possible_duplicates_for_detection,
)
from services.contribution_service import get_contribution_summary
from services.detector import YoloDetector, resolve_model_path
from services.events import utc_now
from services.notification_service import get_notifications, mark_notification_read, unread_count

from app.ui.components import NAV_PAGE_STATE_KEY
from auth_helpers import set_page, sign_in

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "app1.py"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
USER_PASSWORD = "Phase7Pass123"
ADMIN_PASSWORD = "Phase7Admin123"


class _FakeArray:
    def __init__(self, value) -> None:
        self.value = np.asarray(value)

    def cpu(self):
        return self

    def numpy(self):
        return self.value


class _FakeYoloBox:
    def __init__(self, bbox, confidence: float = 0.95) -> None:
        self.xyxy = [_FakeArray(bbox)]
        self.conf = [_FakeArray(confidence)]


class _FakeResult:
    def __init__(self, boxes) -> None:
        self.boxes = boxes


class _FakeDetector:
    def __init__(self) -> None:
        self.model = object()
        self.predict_calls: list[tuple[tuple[int, ...], float]] = []

    def predict(self, frame, confidence: float):
        self.predict_calls.append((tuple(np.asarray(frame).shape), confidence))
        return [_FakeResult([_FakeYoloBox((2, 2, 20, 18)), _FakeYoloBox((35, 25, 60, 45))])]

    def boxes_to_detections(self, boxes, frame_height: int, frame_width: int) -> list[Detection]:
        specs = ((2.0, 2.0, 20.0, 18.0), (35.0, 25.0, 60.0, 45.0))
        return [
            Detection(
                bbox=bbox,
                confidence=0.95,
                frame_width=frame_width,
                frame_height=frame_height,
            )
            for bbox in specs[: len(boxes)]
        ]


class _FakeUpload(BytesIO):
    def __init__(self, data: bytes, name: str, file_id: str) -> None:
        super().__init__(data)
        self.name = name
        self.type = "application/octet-stream"
        self.size = len(data)
        self.file_id = file_id


class _FakeCapture:
    def __init__(self, frames) -> None:
        self.frames = list(frames)
        self.index = 0

    def isOpened(self) -> bool:
        return True

    def read(self):
        if self.index >= len(self.frames):
            return False, None
        frame = self.frames[self.index]
        self.index += 1
        return True, frame.copy()

    def get(self, property_id):
        if property_id == cv2.CAP_PROP_FPS:
            return 25.0
        return len(self.frames)

    def release(self) -> None:
        return None


@pytest.fixture()
def phase7_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = tmp_path / "phase7.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    engine = create_engine(
        db_url,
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
    monkeypatch.setenv("AUTH_SESSION_SECRET", "phase7-test-session-secret")
    monkeypatch.setenv("ADMIN_EMAIL", "admin@phase7.test")
    monkeypatch.setenv("ADMIN_PASSWORD", ADMIN_PASSWORD)
    monkeypatch.setenv("ADMIN_NAME", "Phase Seven Admin")
    monkeypatch.setenv("POTHOLE_COMPLAINT_MEDIA_DIR", str(tmp_path / "evidence"))
    monkeypatch.setattr(st, "cache_resource", lambda **kwargs: (lambda function: function))

    detector = _FakeDetector()
    monkeypatch.setattr("services.detector.get_detector", lambda: detector)

    auth.ensure_admin()
    user = auth.register_user(
        "Phase Seven User",
        "user@phase7.test",
        "9876543210",
        USER_PASSWORD,
        "Patna",
    )
    second_user = auth.register_user(
        "Other Phase Seven User",
        "other@phase7.test",
        "9876543211",
        "OtherPass123",
        "Patna",
    )
    admin = _stored_user("admin@phase7.test")
    yield SimpleNamespace(
        engine=engine,
        db_path=db_path,
        db_url=db_url,
        tmp_path=tmp_path,
        user=user,
        second_user=second_user,
        admin=admin,
        detector=detector,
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


def _sign_in(app: AppTest, user: User, password: str) -> None:
    sign_in(
        app,
        email=user.email,
        full_name=user.full_name,
        password=password,
        mobile=user.mobile,
    )


def _app(page: str = "home", user: User | None = None, password: str = USER_PASSWORD) -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=120)
    set_page(app, page)
    if user is not None:
        _sign_in(app, user, password)
    return app


def _page(app: AppTest) -> str:
    return str(app.session_state.get(NAV_PAGE_STATE_KEY, "home"))


def _png_bytes(color: tuple[int, int, int] = (40, 160, 90)) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (64, 48), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _patch_uploader(monkeypatch: pytest.MonkeyPatch, uploads: dict[str, dict]) -> None:
    def fake_file_uploader(label: str, *args, **kwargs):
        upload = uploads.get(label)
        if not upload:
            return None
        return _FakeUpload(
            upload["bytes"],
            upload["name"],
            upload.get("file_id", upload["name"]),
        )

    monkeypatch.setattr(st, "file_uploader", fake_file_uploader)


def _detection_payload(
    session_suffix: str,
    *,
    latitude: float | None = 25.5941,
    longitude: float | None = 85.1376,
    severity: str = "Severe",
    confidence: float = 0.95,
    source_type: str = "Image",
) -> dict:
    has_gps = latitude is not None and longitude is not None
    timestamp = utc_now()
    return {
        "session_id": f"phase7-{session_suffix}",
        "confidence": confidence,
        "severity": severity,
        "timestamp": timestamp,
        "source_type": source_type,
        "gps_accuracy_m": 5.0 if has_gps else None,
        "gps_timestamp": timestamp if has_gps else None,
        "location_source": "Browser GPS" if has_gps else "Unavailable",
        "latitude": latitude,
        "longitude": longitude,
        "location_verified": has_gps,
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


def _detection(session_suffix: str, **kwargs) -> dict:
    record = repository.insert_detection(_detection_payload(session_suffix, **kwargs))
    detection = repository.get_detection(record.detection_id)
    assert detection is not None
    return detection


def _complaint(
    database,
    session_suffix: str,
    *,
    latitude: float | None = 25.5941,
    road_name: str = "Station Road",
    city: str = "Patna",
    allow_duplicate: bool = True,
) -> dict:
    detection = _detection(session_suffix, latitude=latitude)
    return file_complaint(
        actor=_actor(database.user),
        detection_id=detection["detection_id"],
        title=f"Phase seven complaint {session_suffix}",
        description="Integration complaint created from a persisted AI detection.",
        road_name=road_name,
        city=city,
        state="Bihar",
        annotated_image_bytes=_png_bytes(),
        original_media_bytes=_png_bytes((30, 60, 120)),
        allow_duplicate=allow_duplicate,
    )


def _count(model, **filters) -> int:
    with connection.database_session() as session:
        statement = select(func.count()).select_from(model)
        for field, value in filters.items():
            statement = statement.where(getattr(model, field) == value)
        return session.scalar(statement)


def _notification_count(user_id: int, notification_type: str) -> int:
    return _count(
        Notification,
        recipient_user_id=user_id,
        notification_type=notification_type,
    )


def test_user_registration_login_bad_password_and_logout_flow(phase7_database) -> None:
    app = _app("register")
    app.run()
    assert not app.exception

    email = "flow.user@phase7.test"
    password = "FlowPass123"
    app.text_input[0].set_value("Flow User")
    app.text_input[1].set_value(email)
    app.text_input[2].set_value("9876543212")
    app.text_input[3].set_value(password)
    app.text_input[4].set_value(password)
    app.text_input[5].set_value("Patna")
    next(button for button in app.button if button.label == "Register").click()
    app.run()

    assert not app.exception
    assert _page(app) == "login"
    stored = _stored_user(email)
    assert stored.role == auth.ROLE_USER
    assert stored.password_hash.startswith(("$2a$", "$2b$", "$2y$"))

    app.text_input[0].set_value(email)
    app.text_input[1].set_value("WrongPass123")
    next(button for button in app.button if button.label == "Login").click()
    app.run()

    assert not app.exception
    assert _page(app) == "login"
    assert any("Invalid email or password" in error.value for error in app.error)

    app.text_input[1].set_value(password)
    next(button for button in app.button if button.label == "Login").click()
    app.run()

    assert not app.exception
    assert _page(app) == "dashboard"
    markup = "\n".join(str(item.value) for item in app.markdown)
    assert "Welcome, Flow User" in markup

    next(button for button in app.button if button.label == "Logout").click()
    app.run()

    assert not app.exception
    assert _page(app) == "home"
    assert "auth_token" not in app.session_state
    assert "user" not in app.session_state


def test_admin_login_and_rbac_page_access(phase7_database) -> None:
    admin_app = _app("admin_login")
    admin_app.run()
    admin_app.text_input[0].set_value("admin@phase7.test")
    admin_app.text_input[1].set_value(ADMIN_PASSWORD)
    next(button for button in admin_app.button if button.label == "Login").click()
    admin_app.run()

    assert not admin_app.exception
    assert _page(admin_app) == "admin_dashboard"
    assert any("Admin Dashboard" in item.value for item in admin_app.markdown)

    user_app = _app("admin_dashboard", phase7_database.user)
    user_app.run()

    assert not user_app.exception
    assert any("Access denied" in item.value for item in user_app.error)
    assert not any("Admin Dashboard" in item.value for item in user_app.markdown)


def test_admin_can_open_detection_workspace(phase7_database) -> None:
    admin_app = _app("demo", phase7_database.admin, ADMIN_PASSWORD)
    admin_app.run()

    assert not admin_app.exception
    assert not any("Access denied" in item.value for item in admin_app.error)
    assert any("AI Detection Studio" in item.value for item in admin_app.markdown)


def test_user_dashboard_navigation_preserves_login(phase7_database) -> None:
    app = _app("dashboard", phase7_database.user)
    app.run()

    assert not app.exception
    assert any("Welcome, Phase Seven User" in item.value for item in app.markdown)

    next(
        button for button in app.button
        if button.label == "Open Detection Workspace"
    ).click()
    app.run()

    assert not app.exception
    assert _page(app) == "demo"
    assert "auth_token" in app.session_state
    assert not any(
        "Please log in to access this page" in item.value for item in app.warning
    )


def test_internal_navigation_does_not_use_full_page_links() -> None:
    sources = "\n".join(
        path.read_text(encoding="utf-8")
        for path in APP_PATH.parent.rglob("*.py")
    )
    assert 'href="?page=' not in sources
    assert "st.link_button(" not in sources


def test_image_detection_pipeline_uses_real_detection_result_for_complaint(
    phase7_database,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_uploader(
        monkeypatch,
        {
            "Choose a road image": {
                "bytes": _png_bytes(),
                "name": "phase7-road.png",
                "file_id": "phase7-image",
            }
        },
    )
    app = _app("demo", phase7_database.user)
    app.run()
    app.radio[0].set_value(app.radio[0].options[0])
    app.run()
    next(button for button in app.button if button.label == "Analyze Image").click()
    app.run()

    assert not app.exception
    result = app.session_state["studio_result"]
    assert result["source_type"] == "Image"
    assert result["frame_count"] == 1
    assert result["counts"]["total"] == 2
    assert result["counts"]["severe"] == 2
    assert len(result["detection_ids"]) == 2
    assert phase7_database.detector.predict_calls

    session_id = app.session_state["active_image_session_id"]
    with connection.database_session() as session:
        records = session.scalars(
            select(PotholeDetection).where(PotholeDetection.session_id == session_id)
        ).all()
    assert len(records) == 2

    detection_id = result["detection_ids"][0]
    detection = repository.get_detection(detection_id)
    assert detection is not None
    complaint = file_complaint(
        actor=_actor(phase7_database.user),
        detection_id=detection_id,
        title="Complaint from analyzed image",
        description="Filed from the detection result produced by the image workspace.",
        road_name="Station Road",
        city="Patna",
        state="Bihar",
        annotated_image_bytes=_png_bytes(),
        allowed_session_ids=[session_id],
        allow_duplicate=True,
    )
    assert complaint["detection_id"] == detection_id
    assert UUID(complaint["complaint_id"])

    app.run()
    assert not app.exception
    assert _count(PotholeDetection, session_id=session_id) == 2


def test_video_detection_pipeline_runs_with_stubbed_frames(
    phase7_database,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_uploader(
        monkeypatch,
        {
            "Choose a road video": {
                "bytes": b"phase7-video-bytes",
                "name": "phase7-road.mp4",
                "file_id": "phase7-video",
            }
        },
    )
    frames = [np.zeros((48, 64, 3), dtype=np.uint8) for _ in range(2)]
    monkeypatch.setattr(cv2, "VideoCapture", lambda *args, **kwargs: _FakeCapture(frames))

    app = _app("demo", phase7_database.user)
    app.run()
    app.radio[0].set_value(app.radio[0].options[1])
    app.run()
    next(button for button in app.button if button.label == "Analyze Video").click()
    app.run()

    assert not app.exception
    result = app.session_state["studio_result"]
    assert result["source_type"] == "Video"
    assert result["frame_count"] == 2
    assert result["counts"]["total"] == 4
    assert result["detection_ids"]
    assert _count(PotholeDetection, source_type="Video") >= 1


def test_webcam_detection_pipeline_runs_with_stubbed_camera(
    phase7_database,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = [np.full((48, 64, 3), 40, dtype=np.uint8) for _ in range(2)]
    monkeypatch.setattr(cv2, "VideoCapture", lambda *args, **kwargs: _FakeCapture(frames))
    monkeypatch.setattr(st, "rerun", lambda: None)

    app = _app("demo", phase7_database.user)
    app.run()
    app.radio[0].set_value(app.radio[0].options[2])
    app.run()
    next(button for button in app.button if button.label == "▶  Start Webcam").click()
    app.run()

    assert not app.exception
    result = app.session_state["studio_result"]
    assert result["source_type"] == "Webcam"
    assert result["frame_count"] == 2
    assert result["counts"]["total"] == 4
    assert result["detection_ids"]
    assert _count(PotholeDetection, source_type="Webcam") >= 1


def test_detection_contract_and_model_weights_are_unchanged() -> None:
    model_path = resolve_model_path()
    assert model_path.name == "best.pt"
    assert model_path.is_file()

    box = _FakeYoloBox((10, 20, 250, 200), confidence=0.96)
    detections = YoloDetector.boxes_to_detections([box], 480, 640)
    assert detections[0].bbox == (10.0, 20.0, 250.0, 200.0)
    assert detections[0].confidence == 0.96
    assert detections[0].frame_width == 640
    assert detections[0].frame_height == 480

    repeated = [
        Detection(bbox=(10, 10, 250, 200), confidence=0.95, frame_width=640, frame_height=480),
        Detection(bbox=(300, 20, 560, 220), confidence=0.95, frame_width=640, frame_height=480),
        Detection(bbox=(30, 240, 280, 450), confidence=0.95, frame_width=640, frame_height=480),
    ]
    analysis = run_analysis(repeated)
    assert analysis.summary.total == 3
    assert analysis.summary.severe == 3
    assert analysis.condition == "Poor"
    assert analysis.speed_kmh == 20
    assert analysis.risk_level == "High"


def test_complaint_location_ids_and_duplicate_suggestions(phase7_database) -> None:
    with_gps = _complaint(phase7_database, "gps")
    assert with_gps["latitude"] == 25.5941
    assert with_gps["longitude"] == 85.1376
    assert with_gps["location_source"] == "Browser GPS"

    no_gps_detection = _detection("no-gps", latitude=None, longitude=None)
    manual = file_complaint(
        actor=_actor(phase7_database.user),
        detection_id=no_gps_detection["detection_id"],
        title="Manual location complaint",
        description="Location was entered manually because GPS was unavailable.",
        road_name="Manually entered road",
        city="Bhagalpur",
        state="Bihar",
        annotated_image_bytes=_png_bytes(),
    )
    assert manual["latitude"] is None
    assert manual["longitude"] is None
    assert manual["road_name"] == "Manually entered road"
    assert manual["city"] == "Bhagalpur"

    nearby_detection = _detection("nearby", latitude=25.5942)
    candidates = possible_duplicates_for_detection(
        nearby_detection,
        road_name="Station Road",
        city="Patna",
    )
    assert with_gps["complaint_id"] in [item["complaint_id"] for item in candidates]

    with pytest.raises(ComplaintServiceError, match="Possible duplicate"):
        file_complaint(
            actor=_actor(phase7_database.user),
            detection_id=nearby_detection["detection_id"],
            title="Nearby complaint without confirmation",
            description="This should require duplicate confirmation.",
            road_name="Station Road",
            city="Patna",
            annotated_image_bytes=_png_bytes(),
        )

    confirmed = file_complaint(
        actor=_actor(phase7_database.user),
        detection_id=nearby_detection["detection_id"],
        title="Nearby complaint with confirmation",
        description="This is a genuinely different pothole.",
        road_name="Station Road",
        city="Patna",
        annotated_image_bytes=_png_bytes(),
        allow_duplicate=True,
    )
    assert with_gps["complaint_id"] in confirmed["duplicate_candidate_ids"]

    complaints = list_user_complaints(phase7_database.user.id)
    complaint_ids = [item["complaint_id"] for item in complaints]
    assert len(complaint_ids) == 3
    assert len(set(complaint_ids)) == 3
    assert all(UUID(value) for value in complaint_ids)


def test_admin_workflow_notifications_audit_and_contributions(phase7_database) -> None:
    complaint = _complaint(phase7_database, "workflow")
    complaint_id = complaint["complaint_id"]
    admin = _actor(phase7_database.admin)

    statuses = []
    for action in ("review", "verify", "start_progress"):
        statuses.append(
            perform_admin_action(
                actor=admin,
                complaint_id=complaint_id,
                action=action,
            )["status"]
        )
    resolved = perform_admin_action(
        actor=admin,
        complaint_id=complaint_id,
        action="resolve",
        repair_image_bytes=_png_bytes((20, 200, 90)),
        internal_remarks="Repair inspected and accepted.",
        public_status_update="The pothole has been repaired.",
    )
    statuses.append(resolved["status"])

    assert statuses == ["Under Review", "Verified", "In Progress", "Resolved"]
    assert Path(resolved["after_repair_image_path"]).is_file()
    assert resolved["repair_remarks"] == "Repair inspected and accepted."
    assert resolved["repair_completed_at"]

    expected_types = (
        "status_change_under_review",
        "status_change_verified",
        "status_change_in_progress",
        "status_change_resolved",
    )
    assert all(
        _notification_count(phase7_database.user.id, notification_type) == 1
        for notification_type in expected_types
    )

    with connection.database_session() as session:
        actions = session.scalars(
            select(AuditLog.action).where(AuditLog.complaint_id == complaint_id)
        ).all()
    assert {
        "complaint.created",
        "complaint.review",
        "complaint.verify",
        "complaint.start_progress",
        "complaint.resolve",
    }.issubset(set(actions))

    contributions = get_contribution_summary(phase7_database.user.id)
    assert contributions["total_points"] == 30
    assert "Road Safety Contributor" in contributions["badges"]


def test_notifications_are_recipient_scoped_and_read_state_works(phase7_database) -> None:
    complaint = _complaint(phase7_database, "notifications")

    assert _notification_count(phase7_database.admin.id, "new_complaint") == 1
    assert _notification_count(phase7_database.user.id, "complaint_submitted") == 1
    assert _notification_count(phase7_database.second_user.id, "new_complaint") == 0

    admin_items = get_notifications(
        phase7_database.admin.id,
        notification_type="new_complaint",
    )
    item = admin_items[0]
    assert item["complaint_id"] == complaint["complaint_id"]
    assert item["complaint_title"] == complaint["title"]
    assert item["severity"] == "Severe"
    assert item["priority"] in {"Low", "Normal", "High"}

    notification_id = item["notification_id"]
    assert unread_count(phase7_database.admin.id) == 1
    assert mark_notification_read(phase7_database.second_user.id, notification_id) is False
    assert unread_count(phase7_database.admin.id) == 1
    assert mark_notification_read(phase7_database.admin.id, notification_id) is True
    assert unread_count(phase7_database.admin.id) == 0
    assert get_notifications(phase7_database.admin.id, scope="read")


def test_security_restrictions_for_rbac_cross_user_and_evidence_uploads(phase7_database) -> None:
    password_hash = auth.hash_password("SecurePass123")
    assert password_hash.startswith(("$2a$", "$2b$", "$2y$"))
    assert auth.verify_password("SecurePass123", password_hash)
    assert not auth.verify_password("WrongPass123", password_hash)

    user_actor = _actor(phase7_database.user)
    with pytest.raises(PermissionError, match="Only administrators"):
        auth.create_admin_user(
            user_actor,
            "Rogue Admin",
            "rogue@phase7.test",
            "9876543213",
            "RoguePass123",
        )
    with pytest.raises(AdminAuthorizationError):
        perform_admin_action(
            actor=user_actor,
            complaint_id="missing",
            action="review",
        )

    complaint = _complaint(phase7_database, "security")
    assert get_user_complaint_detail(phase7_database.user.id, complaint["complaint_id"])
    assert get_user_complaint_detail(phase7_database.second_user.id, complaint["complaint_id"]) is None

    app = _app("complaints", phase7_database.second_user, password="OtherPass123")
    app.query_params["complaint_id"] = complaint["complaint_id"]
    app.run()
    assert not app.exception
    assert any("not available for your account" in item.value for item in app.warning)

    with pytest.raises(ValueError, match="supported, readable image"):
        save_complaint_evidence(b"not-an-image", complaint["complaint_id"])


def test_sensitive_configuration_comes_from_environment(
    phase7_database,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    admin_count = _count(User, role=auth.ROLE_ADMIN)
    monkeypatch.delenv("ADMIN_EMAIL", raising=False)
    monkeypatch.delenv("ADMIN_PASSWORD", raising=False)
    auth.ensure_admin()
    assert _count(User, role=auth.ROLE_ADMIN) == admin_count

    monkeypatch.setenv("SMTP_HOST", "smtp.phase7.test")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USER", "no-reply@phase7.test")
    monkeypatch.setenv("SMTP_PASS", "smtp-secret-from-env")
    config = email_module._load_smtp_config()
    assert config == {
        "host": "smtp.phase7.test",
        "port": 587,
        "user": "no-reply@phase7.test",
        "pass": "smtp-secret-from-env",
    }

    for key in ("SMTP_HOST", "SMTP_PORT", "SMTP_USER", "SMTP_PASS"):
        monkeypatch.delenv(key, raising=False)
    assert email_module._load_smtp_config() is None

    auth_source = (PROJECT_ROOT / "app" / "auth.py").read_text(encoding="utf-8")
    email_source = (PROJECT_ROOT / "app" / "email.py").read_text(encoding="utf-8")
    assert 'os.getenv("ADMIN_EMAIL")' in auth_source
    assert 'os.getenv("ADMIN_PASSWORD")' in auth_source
    assert "SMTP_PASS" in email_source
    assert 'st.secrets.get("smtp"' in email_source


def test_database_persistence_and_relationships_survive_restart(
    phase7_database,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    complaint = _complaint(phase7_database, "restart")
    before = {
        "users": _count(User),
        "detections": _count(PotholeDetection),
        "complaints": _count(Complaint),
        "notifications": _count(Notification),
        "audit": _count(AuditLog),
    }

    phase7_database.engine.dispose()
    restarted_engine = create_engine(
        phase7_database.db_url,
        future=True,
        connect_args={"check_same_thread": False},
    )
    restarted_factory = sessionmaker(
        bind=restarted_engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
        future=True,
    )
    monkeypatch.setattr(connection, "engine", restarted_engine)
    monkeypatch.setattr(connection, "SessionLocal", restarted_factory)

    after = {
        "users": _count(User),
        "detections": _count(PotholeDetection),
        "complaints": _count(Complaint),
        "notifications": _count(Notification),
        "audit": _count(AuditLog),
    }
    assert after == before

    with connection.database_session() as session:
        stored = get_complaint_detail(session, complaint["complaint_id"])
        stored_detection = session.get(PotholeDetection, complaint["detection_id"])
    assert stored is not None
    assert stored["user_id"] == phase7_database.user.id
    assert stored["complaint_id"] == complaint["complaint_id"]
    assert stored_detection is not None

    restarted_engine.dispose()
