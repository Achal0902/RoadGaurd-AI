# ═══════════════════════════════════════════════════════════════════════════
#   RoadGuard AI — Road safety and pothole detection
#   app/app.py  |  Run: streamlit run app/app.py
#
#   SINGLE SOURCE OF TRUTH:
#     All condition / speed / warning decisions come from run_analysis()
#     in detection.py.  app.py is display-only — zero decision logic.
#
#   Folder structure:
#   root/
#   ├── app/
#   │   ├── app.py               ← this file
#   │   └── detection.py         ← ONLY decision engine
#   ├── assets/
#   │   └── alert.wav
#   └── best.pt
# ═══════════════════════════════════════════════════════════════════════════

import os
import sys
import base64
import hmac
import tempfile
import time
from datetime import date, datetime
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import streamlit as st
import folium
from streamlit_folium import st_folium
from sqlalchemy.exc import SQLAlchemyError

# ── Resolve project root & add to path ────────────────────────────────────────
_APP_DIR  = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.abspath(os.path.join(_APP_DIR, ".."))
for _p in (_APP_DIR, _ROOT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ── Import the ONE decision engine ────────────────────────────────────────────
from app.detection import (                       # noqa: E402
    Detection, DetectionSummary, RoadAnalysis,
    classify_severity, repeated_location_count, run_analysis,
)
from database.connection import initialize_database
from database.repository import (
    finalize_session,
    filter_detection_history,
    get_detection,
    insert_detection,
    list_gps_detections,
    list_session_summaries,
    start_session,
)
from database.report_repository import (
    REPORT_STATUSES,
    ReportMergeError,
    ReportNotFoundError,
    ReportTransitionError,
    get_report,
    list_reports,
)
from services.complaint_evidence import resolve_evidence_path
from services.complaint_service import (
    ComplaintAuthorizationError,
    ComplaintServiceError,
    default_complaint_description,
    default_complaint_title,
    file_complaint,
    get_user_complaint_detail,
    list_user_complaints,
    possible_duplicates_for_detection,
    recent_detections_for_sessions,
)
from services.detector import DetectorError, get_detector
from services.notification_service import unread_count
from services.events import PotholeEvent, should_record_detection, utc_now
from services.geocoding import serialize_address_details
from services.gps import GpsLocation, render_gps_capture
from services.gps_track import GpsTrack, parse_csv_track, parse_gpx
from services.history import history_statistics, history_to_csv, shape_history_rows
from services.pothole_map import (
    SEVERITIES, build_map, filter_detections, record_date, render_map,
    road_risk_statistics, severity_statistics,
)
from services.reporting import (
    ReportAuthorizationError,
    build_report_heatmap,
    duplicate_radius_m,
    get_report_evidence,
    merge_report_as_duplicate,
    reject_report,
    report_csv,
    report_image_path,
    report_risk_rows,
    report_statistics,
    review_report_status,
    submit_report,
)
from services.safe_routing import (
    build_route_comparison,
    geocode_place,
    get_alternative_routes,
    recommend_safest_route,
)
from app.ui.admin_dashboard import render_admin_dashboard
from app.ui.components import (
    NAV_ACTIVE_PAGE_KEY,
    NAV_NATIVE_PAGE_KEY,
    NAV_PAGE_STATE_KEY,
    NAV_REQUESTED_STATE_KEY,
    info_card,
    metric_card,
    navigate,
    navigate_button,
    page_header,
    redirect,
    render_sidebar_footer,
    render_sidebar_header,
    section_header,
    step_heading,
)
from app.ui.complaint_timeline import render_complaint_timeline
from app.ui.contributions import render_contributions
from app.ui.design_system import apply_global_styles
from app.ui.notification_center import render_notification_center
from app.ui.public_analytics import render_public_analytics
from app.ui.results import DetectionResult, render_results_dashboard

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ROADGUARD AI | Road Intelligence",
    page_icon="🚧",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_global_styles()

# ---------------------------------------------------------------------------
# Authentication integration
# ---------------------------------------------------------------------------
from app.auth import (
    AdminBootstrapError,
    ROLE_ADMIN,
    ROLE_USER,
    ensure_admin,
    get_current_user,
    login_user,
    logout_user,
    register_user,
    require_role,
    set_current_user,
)
import streamlit as st

try:
    ensure_admin()
except AdminBootstrapError as exc:
    st.warning(f"Admin setup warning: {exc}")

page = "home"
_native_selected_page = "home"
_requested_page = st.session_state.get(NAV_PAGE_STATE_KEY)
_active_page = st.session_state.get(NAV_ACTIVE_PAGE_KEY, "home")
_previous_native_page = st.session_state.get(NAV_NATIVE_PAGE_KEY, "home")
_nav_request_pending = bool(st.session_state.pop(NAV_REQUESTED_STATE_KEY, False))
_auth_redirect_notice = st.session_state.pop("auth_redirect_notice", None)

PUBLIC_PAGES = {"home", "about", "public_analytics"}
SHARED_PAGES = {"notifications", "demo", "map", "routes", "reports", "history"}
USER_PAGES = {"dashboard", "complaints", "contributions", *SHARED_PAGES}
ADMIN_PAGES = {"admin_dashboard", *SHARED_PAGES}
ALL_PAGES = PUBLIC_PAGES | USER_PAGES | ADMIN_PAGES | {"register", "login", "admin_login"}

current_user = get_current_user()


def _page_view(key: str):
    def _view() -> None:
        global page, _native_selected_page
        _native_selected_page = key
        page = key
        st.session_state[NAV_PAGE_STATE_KEY] = key

    _view.__name__ = f"show_{key}"
    return _view


def _native_page(
    key: str,
    title: str,
    icon: str,
    *,
    url_path: str,
    hidden: bool = False,
):
    return st.Page(
        _page_view(key),
        title=title,
        icon=icon,
        url_path=url_path,
        visibility="hidden" if hidden else "visible",
    )


_hidden_pages = [
    _native_page("notifications", "Notifications", ":material/notifications:", url_path="notifications", hidden=True),
    _native_page("login", "Sign in", ":material/login:", url_path="login", hidden=True),
    _native_page("register", "Create account", ":material/person_add:", url_path="register", hidden=True),
    _native_page("admin_login", "Admin sign in", ":material/admin_panel_settings:", url_path="admin_login", hidden=True),
]

_workspace_pages = [
    _native_page("home", "Home", ":material/home:", url_path="home"),
    _native_page("demo", "Detection Studio", ":material/videocam:", url_path="demo"),
    _native_page("routes", "Safe Routes", ":material/route:", url_path="routes"),
]
_community_pages = [
    _native_page("reports", "Community Reports", ":material/flag:", url_path="reports"),
    _native_page("history", "Detection History", ":material/history:", url_path="history"),
]
_insight_pages = [
    _native_page("public_analytics", "Public Analytics", ":material/insights:", url_path="public_analytics"),
]
_about_pages = [
    _native_page("about", "About Project", ":material/info:", url_path="about"),
]

if current_user and current_user["role"] == ROLE_USER:
    _workspace_pages.extend([
        _native_page("dashboard", "User Dashboard", ":material/space_dashboard:", url_path="dashboard"),
        _native_page("complaints", "File Complaint", ":material/edit_note:", url_path="complaints"),
    ])
    _community_pages.append(
        _native_page("contributions", "Contributions", ":material/volunteer_activism:", url_path="contributions")
    )

_navigation_sections: dict[str, list] = {
    "Workspace": [*_workspace_pages, *_hidden_pages],
    "Community": _community_pages,
    "Insights": _insight_pages,
    "About": _about_pages,
}
if current_user and current_user["role"] == ROLE_ADMIN:
    _navigation_sections["Administration"] = [
        _native_page("admin_dashboard", "Admin Dashboard", ":material/admin_panel_settings:", url_path="admin_dashboard")
    ]

renderer_ready = st.session_state.get("model_error") is None
render_sidebar_header(
    detector_ready=renderer_ready,
    model_error=st.session_state.get("model_error"),
)
_navigation = st.navigation(_navigation_sections, position="sidebar", expanded=True)
_navigation.run()

if _nav_request_pending and _requested_page in ALL_PAGES:
    page = _requested_page
elif _native_selected_page != _previous_native_page:
    page = _native_selected_page
elif _active_page in ALL_PAGES:
    page = _active_page
else:
    page = _native_selected_page

st.session_state[NAV_NATIVE_PAGE_KEY] = _native_selected_page
st.session_state[NAV_ACTIVE_PAGE_KEY] = page
st.session_state[NAV_PAGE_STATE_KEY] = page

render_sidebar_footer(
    current_user=current_user,
    unread_count=unread_count(int(current_user["id"])) if current_user else 0,
)

if page == "register":
    if get_current_user():
        st.info("You are already logged in.")
        if st.button("Go to User Dashboard"):
            redirect("dashboard")
    else:
        st.title("User Registration")
        with st.form("registration_form"):
            full_name = st.text_input("Full Name")
            email = st.text_input("Email Address")
            mobile = st.text_input("Mobile Number")
            password = st.text_input("Password", type="password")
            confirm_password = st.text_input("Confirm Password", type="password")
            address = st.text_input("Address (optional)")
            submitted = st.form_submit_button("Register")
            if submitted:
                try:
                    register_user(
                        full_name,
                        email,
                        mobile,
                        password,
                        address or None,
                    )
                    st.success("Registration successful. You can now log in.")
                    navigate("login")
                    st.rerun()
                except (ValueError, PermissionError) as exc:
                    st.error(str(exc))
        st.caption("Already have an account?")
        if st.button("Go to Login"):
            redirect("login")
    st.stop()
elif page == "login":
    if get_current_user():
        st.info("You are already logged in.")
        if st.button("Go to User Dashboard"):
            redirect("dashboard")
        st.stop()
    st.title("User Login")
    if _auth_redirect_notice:
        st.warning(str(_auth_redirect_notice))
    with st.form("login_form"):
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Login")
        if submitted:
            try:
                user = login_user(email, password)
                set_current_user(user)
                st.success(f"Welcome, {user.full_name}!")
                navigate("dashboard")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    if st.button("Register New Account"):
        redirect("register")
    st.stop()
elif page == "admin_login":
    if get_current_user():
        st.info("You are already logged in.")
        if st.button("Go to Admin Dashboard"):
            redirect("admin_dashboard")
        st.stop()
    st.title("Admin Login")
    if _auth_redirect_notice:
        st.warning(str(_auth_redirect_notice))
    with st.form("admin_login_form"):
        email = st.text_input("Admin Email")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Login")
        if submitted:
            try:
                user = login_user(email, password, expected_role=ROLE_ADMIN)
                set_current_user(user)
                st.success(f"Admin logged in: {user.full_name}")
                navigate("admin_dashboard")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    st.stop()

if page not in ALL_PAGES:
    page = "home"

if page in SHARED_PAGES:
    if not current_user:
        st.session_state["auth_redirect_notice"] = "Please log in to access this page."
        redirect("login")
elif page in ADMIN_PAGES:
    if not current_user:
        st.session_state["auth_redirect_notice"] = "Admin login required."
        redirect("admin_login")
    require_role(ROLE_ADMIN)
elif page in USER_PAGES:
    if not current_user:
        st.session_state["auth_redirect_notice"] = "Please log in to access this page."
        redirect("login")
    require_role(ROLE_USER)

if page == "public_analytics":
    render_public_analytics()
    st.stop()

if page == "contributions":
    require_role(ROLE_USER)
    render_contributions(current_user)
    st.stop()

if page == "notifications":
    render_notification_center(current_user)
    st.stop()

if page == "admin_dashboard":
    require_role(ROLE_ADMIN)
    render_admin_dashboard(current_user)
    st.stop()

# ── MODEL ─────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    try:
        return get_detector().model
    except DetectorError as exc:
        st.session_state["model_error"] = str(exc)
    return None

model = load_model()
initialize_database()


def predict_frame(frame, confidence: float):
    """Run shared YOLO inference for an image, video, or webcam frame."""
    return get_detector().predict(frame, confidence)


# ── SESSION STATE ──────────────────────────────────────────────────────────────
_DEFAULTS = {
    "run_webcam":          False,
    "last_alert":          0.0,
    "prev_condition":      None,
    "last_frame":          None,
    "last_analysis":       None,
    "studio_result":       None,
    "accumulated_dets":    [],
    "frame_summaries":     [],
    "last_img_name":       None,
    "last_img_file_key":   None,
    "last_img_request_key": None,
    "last_vid_name":       None,
    "last_vid_key":        None,
    "vid_bytes":            b"",
    "vid_processed":        False,
    "video_processing":     False,
    "vid_stopped_by_user":  False,
    "vid_duration_sec":     0,
    "vid_worst_frame":      0,
    "vid_worst_seen":       "Good",
    "vid_acc":              {"total": 0, "minor": 0, "moderate": 0, "severe": 0},
    "vid_frames_processed": 0,
    "vid_frames_potholes":  0,
    "gps_location":         None,
    "pothole_events":       [],
    "gps_event_cooldown":   3.0,
    "gps_event_iou":        0.5,
    "last_img_event_key":   None,
    "detection_session_id": str(uuid4()),
    "risk_gps_points": [],
    "active_image_session_id": None,
    "active_video_session_id": None,
    "active_webcam_session_id": None,
    "gps_track": None,
    "gps_track_key": None,
}
for _k, _v in _DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ── CURRENT PAGE ───────────────────────────────────────────────────────────────
if page not in {
    "home", "about", "dashboard", "demo", "complaints", "notifications",
    "history", "map", "routes", "reports", "contributions", "public_analytics",
}:
    page = "home"

# ══════════════════════════════════════════════════════════════════════════════
#   YOLO → Detection list  (only conversion — no logic)
# ══════════════════════════════════════════════════════════════════════════════

def yolo_boxes_to_detections(boxes, frame_h: int, frame_w: int) -> list[Detection]:
    """Convert raw YOLO boxes to Detection objects. No severity / condition logic."""
    return get_detector().boxes_to_detections(boxes, frame_h, frame_w)


def record_pothole_events(
    detections: list[Detection],
    source_type: str,
    location: GpsLocation | None,
    recent_events: list[dict],
    *,
    road_condition: str = "Unknown",
    recommended_speed_kmh: int | None = None,
    session_id: str | None = None,
    frame_number: int | None = None,
    original_filename: str | None = None,
    video_timestamp_sec: float | None = None,
    location_source: str | None = None,
    original_image_reference: str | None = None,
    annotated_image_reference: str | None = None,
    annotated_video_reference: str | None = None,
    throttle: bool = True,
) -> list[dict]:
    """Record session events without persisting or claiming unavailable GPS."""
    now = time.monotonic()
    recorded = []
    for detection in detections:
        if throttle and not should_record_detection(
            detection.bbox,
            recent_events,
            now,
            st.session_state.gps_event_cooldown,
            st.session_state.gps_event_iou,
        ):
            continue
        severity = classify_severity(detection)
        x1, y1, x2, y2 = detection.bbox
        event = PotholeEvent(
            session_id=session_id or st.session_state.detection_session_id,
            confidence=detection.confidence,
            severity=severity,
            timestamp=utc_now(),
            gps_timestamp=location.timestamp if location else None,
            source_type=source_type,
            gps_accuracy_m=location.accuracy_m if location else None,
            location_source=location_source or ("Browser GPS" if location else "Unavailable"),
            latitude=location.latitude if location else None,
            longitude=location.longitude if location else None,
            location_verified=bool(location),
            bbox=detection.bbox,
            road_condition=road_condition,
            risk_level={"Minor": "low", "Moderate": "medium", "Severe": "high"}[severity],
            status="new",
            object_class="pothole",
            bbox_x1=x1,
            bbox_y1=y1,
            bbox_x2=x2,
            bbox_y2=y2,
            frame_number=frame_number,
            image_width=detection.frame_width,
            image_height=detection.frame_height,
            original_filename=original_filename,
            video_timestamp_sec=video_timestamp_sec,
            recommended_speed_kmh=recommended_speed_kmh,
            address_details=(
                serialize_address_details(location.address) if location else None
            ),
            original_image_reference=original_image_reference,
            annotated_image_reference=annotated_image_reference,
            annotated_video_reference=annotated_video_reference,
        ).as_dict()
        event["detection_id"] = str(uuid4())
        event["_monotonic"] = now
        recent_events.append(event)
        persisted_event = {key: value for key, value in event.items() if key != "_monotonic"}
        insert_detection(persisted_event)
        recorded.append(event)
    return recorded


def accumulate_analysis(acc: dict) -> RoadAnalysis:
    """
    Cumulative approach — sum of ALL detections across the entire session.

    acc = {"total": int, "minor": int, "moderate": int, "severe": int}

    Builds a synthetic DetectionSummary from cumulative counts and calls
    run_analysis() exactly once.
    """
    if not acc or acc.get("total", 0) == 0:
        return run_analysis([])

    synthetic: list[Detection] = []
    FW, FH     = 1280, 720
    frame_area = FW * FH

    for _ in range(acc.get("minor", 0)):
        side = (0.002 * frame_area) ** 0.5
        synthetic.append(Detection(bbox=(0.0, 0.0, side, side),
                                   confidence=0.9, frame_width=FW, frame_height=FH))
    for _ in range(acc.get("moderate", 0)):
        side = (0.012 * frame_area) ** 0.5
        synthetic.append(Detection(bbox=(0.0, 0.0, side, side),
                                   confidence=0.9, frame_width=FW, frame_height=FH))
    for _ in range(acc.get("severe", 0)):
        side = (0.030 * frame_area) ** 0.5
        synthetic.append(Detection(bbox=(0.0, 0.0, side, side),
                                   confidence=0.9, frame_width=FW, frame_height=FH))

    return run_analysis(synthetic)


# ══════════════════════════════════════════════════════════════════════════════
#   FRAME ANNOTATION  (visual only — reads analysis for colours, no decisions)
# ══════════════════════════════════════════════════════════════════════════════

_SEV_BGR   = {"Minor": (34, 197, 94), "Moderate": (30, 180, 245), "Severe": (60, 60, 238)}
_SEV_THICK = {"Minor": 2, "Moderate": 3, "Severe": 4}
_COND_BGR  = {"Good": (34, 197, 94), "Moderate": (30, 165, 245), "Poor": (60, 60, 238)}


def draw_boxes(frame: np.ndarray, analysis: RoadAnalysis,
               fps: float = 0.0, conf_thresh: float = 0.25) -> np.ndarray:
    """Draw bounding boxes + HUD bar. All values read from analysis — no new logic."""
    frame   = frame.copy()
    img_h, img_w = frame.shape[:2]

    for det in analysis.summary.detections:
        sev   = classify_severity(det)
        color = _SEV_BGR[sev]
        thick = _SEV_THICK[sev]
        x1, y1, x2, y2 = map(int, det.bbox)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)

        label = f"{sev} | {int(det.confidence * 100)}%"
        font  = cv2.FONT_HERSHEY_SIMPLEX
        fsc, ftk = 0.50, 1
        (tw, th), bl = cv2.getTextSize(label, font, fsc, ftk)
        lx1, ly1 = x1, max(y1 - th - bl - 8, 0)
        cv2.rectangle(frame, (lx1, ly1), (lx1 + tw + 8, y1), color, -1)
        cv2.putText(frame, label, (lx1 + 4, y1 - bl - 2),
                    font, fsc, (255, 255, 255), ftk, cv2.LINE_AA)

    # HUD top bar
    fps_str  = f"{fps:.0f}" if fps > 0 else "--"
    bar_text = (f"  FPS: {fps_str}   |   Potholes: {analysis.summary.total}"
                f"   |   Conf: {conf_thresh:.2f}  ")
    font     = cv2.FONT_HERSHEY_SIMPLEX
    fsc, ftk = 0.55, 2
    (_, bh), bl = cv2.getTextSize(bar_text, font, fsc, ftk)

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (img_w, bh + bl + 14), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    cv2.putText(frame, bar_text, (8, bh + 8), font, fsc, (200, 200, 200), ftk, cv2.LINE_AA)

    tag = f"  {analysis.condition}  "
    (tw, th), tbl = cv2.getTextSize(tag, font, fsc, ftk)
    cv2.rectangle(frame, (img_w - tw - 12, 2), (img_w - 2, th + tbl + 12),
                  _COND_BGR[analysis.condition], -1)
    cv2.putText(frame, tag, (img_w - tw - 8, bh + 8),
                font, fsc, (255, 255, 255), ftk, cv2.LINE_AA)

    return frame


# ══════════════════════════════════════════════════════════════════════════════
#   ALERT SOUND
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def _alert_b64() -> str:
    path = os.path.join(_ROOT_DIR, "assets", "alert.wav")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    return ""

_ALERT_CACHE: dict = {}

def play_alert(current_condition: str):
    """
    Fire alert sound when condition changes to Poor.
    3-second cooldown. Never links with any report generation.
    """
    now  = time.time()
    prev = st.session_state.get("prev_condition", None)

    should_alert = (current_condition == "Poor") and (prev != current_condition)
    cooldown_ok  = (now - st.session_state.last_alert > 3.0)

    if should_alert and cooldown_ok:
        if _ALERT_CACHE.get("html") is None:
            b64 = _alert_b64()
            if b64:
                _ALERT_CACHE["html"] = (
                    f'<script>(function(){{'
                    f'try{{var b=atob("{b64}");'
                    f'var a=new Uint8Array(b.length);'
                    f'for(var i=0;i<b.length;i++)a[i]=b.charCodeAt(i);'
                    f'var u=URL.createObjectURL(new Blob([a],{{type:"audio/wav"}}));'
                    f'var x=new Audio(u);x.volume=0.85;'
                    f'x.play().catch(function(){{}});'
                    f'}}catch(e){{}}}})()</script>'
                )
        if _ALERT_CACHE.get("html"):
            st.components.v1.html(_ALERT_CACHE["html"], height=0)
        st.session_state.last_alert = now

    st.session_state.prev_condition = current_condition


# ══════════════════════════════════════════════════════════════════════════════
#   DASHBOARD HTML  —  reads only RoadAnalysis fields, zero logic
# ══════════════════════════════════════════════════════════════════════════════

_C = {
    "Good":     {"hex": "#22c55e", "glow": "rgba(34,197,94,0.35)",  "bg": "rgba(34,197,94,.08)",  "icon": "🟢", "label_bg": "#052e16"},
    "Moderate": {"hex": "#f59e0b", "glow": "rgba(245,158,11,0.35)", "bg": "rgba(245,158,11,.08)", "icon": "🟡", "label_bg": "#1c1003"},
    "Poor":     {"hex": "#ef4444", "glow": "rgba(239,68,68,0.40)",  "bg": "rgba(239,68,68,.08)",  "icon": "🔴", "label_bg": "#1f0505"},
}


def _dashboard_html(analysis: RoadAnalysis) -> str:
    """
    Build dashboard HTML from RoadAnalysis fields.
    NO score. NO density. NO rule trace. NO FPS. NO logic — display only.

    4-part flow (data → diagnosis → action → alert):
      1. Pothole Counts  — Total / Minor / Moderate / Severe pills
      2. Road Condition  — condition value with colour glow
      3. Recommended Speed — km/h value
      4. Alert Message   — warning banner
    """
    s     = analysis.summary
    cond  = analysis.condition
    speed = analysis.speed_kmh
    warn  = analysis.warning

    cc  = _C[cond]
    ch  = cc["hex"]
    cg  = cc["glow"]
    cb  = cc["bg"]
    ci  = cc["icon"]
    clb = cc["label_bg"]

    sg   = "font-family:Inter,system-ui,sans-serif;"
    mono = "font-family:ui-monospace,Consolas,monospace;"

    def section_label(text):
        return (
            f'<div style="font-size:.56rem;font-weight:700;color:#94A3B8;'
            f'letter-spacing:2.8px;text-transform:uppercase;margin-bottom:10px;">'
            f'{text}</div>'
        )

    def card(content, accent=False):
        border = f'border:1px solid {ch}44;box-shadow:0 0 20px {cg};' if accent else 'border:1px solid #24354C;'
        return (
            f'<div style="background:#162235;{border}'
            f'border-radius:14px;padding:15px 16px;">'
            f'{content}'
            f'</div>'
        )

    # ── 1. Pothole Counts ─────────────────────────────────────────────────────
    def pill(val, lbl, col):
        return (
            f'<div style="flex:1;min-width:0;background:#111C2E;border:1px solid #24354C;'
            f'border-radius:10px;padding:11px 6px;text-align:center;">'
            f'<div style="{mono}font-size:1.4rem;font-weight:600;line-height:1;'
            f'margin-bottom:4px;color:{col};">{val}</div>'
            f'<div style="font-size:.54rem;font-weight:600;letter-spacing:1.3px;'
            f'text-transform:uppercase;color:#94A3B8;">{lbl}</div>'
            f'</div>'
        )

    counts_content = (
        section_label("① Pothole Counts") +
        f'<div style="display:flex;gap:7px;">'
        f'{pill(s.total,    "Total",    "#c8c8c8")}'
        f'{pill(s.minor,    "Minor",    "#22c55e")}'
        f'{pill(s.moderate, "Moderate", "#f59e0b")}'
        f'{pill(s.severe,   "Severe",   "#ef4444")}'
        f'</div>'
    )

    # ── 2. Road Condition ─────────────────────────────────────────────────────
    condition_content = (
        section_label("② Road Condition") +
        f'<div style="display:flex;align-items:center;justify-content:space-between;">'
        f'<div style="{mono}font-size:2.4rem;font-weight:600;color:{ch};line-height:1;'
        f'letter-spacing:-1px;text-shadow:0 0 28px {cg};">{ci} {cond}</div>'
        f'<div style="font-size:.62rem;font-weight:700;color:{ch};letter-spacing:2.5px;'
        f'text-transform:uppercase;background:{clb};padding:4px 10px;'
        f'border-radius:6px;border:1px solid {ch}33;">{cond.upper()}</div>'
        f'</div>'
    )

    # ── 3. Recommended Speed ──────────────────────────────────────────────────
    speed_content = (
        section_label("③ Recommended Speed") +
        f'<div style="display:flex;align-items:flex-end;gap:6px;">'
        f'<div style="{mono}font-size:3.2rem;font-weight:600;color:{ch};line-height:1;'
        f'text-shadow:0 0 24px {cg};">{speed}</div>'
        f'<div style="display:flex;flex-direction:column;gap:1px;padding-bottom:4px;">'
        f'<div style="font-size:.62rem;font-weight:700;color:{ch};'
        f'letter-spacing:1.5px;text-transform:uppercase;">km/h</div>'
        f'<div style="font-size:.56rem;color:#94A3B8;letter-spacing:1px;'
        f'text-transform:uppercase;">max safe speed</div>'
        f'</div>'
        f'</div>'
    )

    # ── 4. Alert Message ──────────────────────────────────────────────────────
    alert_content = (
        section_label("④ Alert") +
        f'<div style="background:{cb};border:1.5px solid {ch}55;border-radius:9px;'
        f'padding:10px 13px;font-size:.82rem;font-weight:600;color:{ch};'
        f'line-height:1.5;">{warn}</div>'
    )
    risk_content = (
        section_label("⑤ Road Risk") +
        f'<div style="display:flex;align-items:flex-end;justify-content:space-between;gap:8px;">'
        f'<div style="{mono}font-size:2.2rem;font-weight:600;color:{ch};line-height:1;">'
        f'{analysis.road_risk_score:.1f}<span style="font-size:.7rem;color:#94A3B8;">/100</span></div>'
        f'<div style="font-size:.68rem;font-weight:700;color:{ch};text-transform:uppercase;">'
        f'{analysis.risk_level} Risk</div>'
        f'</div>'
        f'<div style="margin-top:8px;font-size:.62rem;color:#94A3B8;">'
        f'Density: {analysis.density_count} detections · '
        f'Repeated locations: {analysis.repeated_location_count}</div>'
    )

    return (
        f'<div style="display:flex;flex-direction:column;gap:8px;{sg}">'
        f'{card(counts_content)}'
        f'{card(condition_content, accent=True)}'
        f'{card(speed_content, accent=True)}'
        f'{card(alert_content)}'
        f'{card(risk_content)}'
        f'</div>'
    )


def render_dashboard(analysis: RoadAnalysis, ph=None):
    html = _dashboard_html(analysis)
    if ph is not None:
        ph.markdown(html, unsafe_allow_html=True)
    else:
        st.markdown(html, unsafe_allow_html=True)


def _format_file_size(size_bytes: int) -> str:
    if size_bytes >= 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f} MB"
    return f"{size_bytes / 1024:.1f} KB"


def _encode_result_frame(frame: np.ndarray) -> bytes:
    encoded, buffer = cv2.imencode(".png", frame)
    if not encoded:
        raise RuntimeError("Could not encode the annotated result image.")
    return buffer.tobytes()


def _average_confidence(detections: list[Detection]) -> float | None:
    if not detections:
        return None
    return sum(detection.confidence for detection in detections) / len(detections)


def _clear_studio_results() -> None:
    st.session_state.studio_result = None
    st.session_state.studio_detection_ids = []
    st.session_state.last_analysis = None
    st.session_state.last_frame = None
    st.session_state.last_img_request_key = None
    st.session_state.vid_processed = False
    st.session_state.video_processing = False


def _clear_image_workspace() -> None:
    st.session_state["image_upload"] = None
    st.session_state.last_img_name = None
    st.session_state.last_img_file_key = None
    _clear_studio_results()


def _clear_video_workspace() -> None:
    st.session_state["video_upload"] = None
    st.session_state["video_gps_track"] = None
    st.session_state.last_vid_key = None
    st.session_state.last_vid_name = None
    st.session_state.vid_bytes = b""
    st.session_state.vid_processed = False
    st.session_state.video_processing = False
    st.session_state.vid_stopped_by_user = False
    st.session_state.active_video_session_id = None
    st.session_state.gps_track = None
    st.session_state.gps_track_key = None
    _clear_studio_results()


# Idle placeholder
_IDLE = RoadAnalysis(
    condition="Good", speed_kmh=60,
    warning="✅  Road is safe for driving.",
    summary=DetectionSummary(total=0, minor=0, moderate=0, severe=0),
    display_score=100.0,
    risk_level="Low",
    road_risk_score=0.0,
    risk_breakdown={"severity_confidence": 0.0, "density": 0.0, "repeated_locations": 0.0},
    density_count=0,
    repeated_location_count=0,
)


# Shared UI styling and sidebar navigation are initialized above.

FOOTER_HTML = """
<div class="pp-footer">
  <div class="pp-footer-brand">RoadGuard AI</div>
  <div class="pp-footer-sub">AI road intelligence for safer journeys</div>
  <div class="pp-footer-copy">AI-powered pothole detection · built for safer rides</div>
</div>
"""


def render_footer() -> None:
    st.markdown(FOOTER_HTML, unsafe_allow_html=True)
    footer_links = (
        ("Dashboard", "home"),
        ("Detection Workspace", "demo"),
        ("Safe Routes", "routes"),
        ("Analytics & Reports", "reports"),
        ("Detection History", "history"),
        ("About Project", "about"),
    )
    columns = st.columns(len(footer_links))
    for column, (label, target) in zip(columns, footer_links):
        with column:
            navigate_button(
                label,
                target,
                key=f"footer_nav_{target}",
                use_container_width=True,
            )


# ╔══════════════════════════════════════════════════════════════════════════════╗
#   PAGE ▸ USER DASHBOARD
# ╚══════════════════════════════════════════════════════════════════════════════╝
if page == "dashboard":
    user = require_role(ROLE_USER)
    page_header(
        f"Welcome, {user['full_name']}",
        "Your RoadGuard AI workspace for detection, history and road intelligence.",
        eyebrow="USER DASHBOARD",
        icon="▣",
    )
    metric_col_1, metric_col_2, metric_col_3 = st.columns(3)
    with metric_col_1:
        metric_card("Account", user["email"], "Signed in", tone="blue")
    with metric_col_2:
        metric_card("Role", user["role"], "Access level", tone="cyan")
    with metric_col_3:
        metric_card("Detection modes", "3", "Image · Video · Webcam", tone="green")
    section_header("Continue", "Open the detection workspace, review results, or file a complaint.")
    action_col_1, action_col_2, action_col_3 = st.columns(3)
    with action_col_1:
        navigate_button(
            "Open Detection Workspace",
            "demo",
            key="dashboard_open_demo",
            use_container_width=True,
        )
    with action_col_2:
        navigate_button(
            "View Detection History",
            "history",
            key="dashboard_open_history",
            use_container_width=True,
        )
    with action_col_3:
        navigate_button(
            "File a Complaint",
            "complaints",
            key="dashboard_open_complaints",
            use_container_width=True,
        )
    render_footer()
    st.stop()


if page == "complaints":
    user = require_role(ROLE_USER)
    page_header(
        "File a Complaint",
        "Turn a saved AI detection into an official pothole complaint with original evidence.",
        eyebrow="COMPLAINT SUBMISSION",
        icon="✎",
    )

    requested_complaint = st.query_params.get("complaint_id")
    if isinstance(requested_complaint, list):
        requested_complaint = requested_complaint[0] if requested_complaint else None
    if requested_complaint:
        detail = get_user_complaint_detail(user["id"], requested_complaint)
        if detail is None:
            st.warning("That complaint is not available for your account.")
        else:
            section_header("Complaint details", "Status information shared by the review team.")
            detail_col, evidence_col = st.columns([1.4, 1])
            with detail_col:
                st.write(f"**ID:** {detail['complaint_id']}")
                st.write(f"**Status:** {detail['status']}")
                st.write(f"**Priority:** {detail['priority']}")
                if detail.get("priority_score") is not None:
                    st.write(f"**Rule-based priority score:** {detail['priority_score']}/100")
                st.write(f"**Submitted:** {detail['created_at']}")
                if detail.get("reviewed_at"):
                    st.write(f"**Reviewed:** {detail['reviewed_at']}")
                if detail.get("status"):
                    st.write(f"**Public status update:** {detail.get('public_status_update') or 'Pending update'}")
                if detail.get("rejection_reason"):
                    st.write(f"**Rejection reason:** {detail['rejection_reason']}")
            with evidence_col:
                original_path = resolve_evidence_path(
                    detail.get("original_evidence_path") or ""
                )
                after_path = resolve_evidence_path(
                    detail.get("after_repair_image_path") or ""
                )
                if original_path:
                    st.image(str(original_path), use_container_width=True, caption="Original evidence")
                if after_path:
                    st.image(str(after_path), use_container_width=True, caption="After repair evidence")
                if detail.get("repair_completed_at"):
                    st.write(f"**Repair completed:** {detail['repair_completed_at']}")
                if detail.get("repair_remarks"):
                    st.write(f"**Repair remarks:** {detail['repair_remarks']}")
            render_complaint_timeline(detail["complaint_id"])

    session_ids = [
        value for value in (
            st.session_state.get("active_image_session_id"),
            st.session_state.get("active_video_session_id"),
            st.session_state.get("active_webcam_session_id"),
        ) if value
    ]
    detections = recent_detections_for_sessions(session_ids, limit=100)
    if not detections:
        info_card(
            "No AI detections in this session",
            "Run image, video, or webcam detection first. Complaints can only be created from real AI-detected potholes.",
        )
        navigate_button(
            "Open Detection Workspace",
            "demo",
            key="complaints_open_demo",
            use_container_width=True,
        )
        render_footer()
        st.stop()

    requested_id = st.query_params.get("detection_id")
    if isinstance(requested_id, list):
        requested_id = requested_id[0] if requested_id else None
    detection_map = {item["detection_id"]: item for item in detections}
    selected_id = requested_id if requested_id in detection_map else detections[0]["detection_id"]
    labels = {
        f"{item['detection_id'][:8]} · {item['severity']} · {item['timestamp']}": item["detection_id"]
        for item in detections
    }
    selected_label = next(
        label for label, value in labels.items() if value == selected_id
    )
    selected_label = st.selectbox("AI-detected pothole", list(labels), index=list(labels).index(selected_label))
    detection = detection_map[labels[selected_label]]

    section_header("Detection evidence", "Only persisted AI results are used for complaint evidence.")
    evidence_col, facts_col = st.columns([1, 1.25])
    studio_result = st.session_state.get("studio_result")
    studio_ids = st.session_state.get("studio_detection_ids", [])
    evidence_bytes = None
    with evidence_col:
        if studio_result and detection["detection_id"] in studio_ids:
            evidence_bytes = studio_result.get("annotated_image")
        if evidence_bytes:
            st.image(evidence_bytes, use_container_width=True)
        else:
            saved_evidence = resolve_evidence_path(detection.get("annotated_image_reference") or "")
            if saved_evidence:
                st.image(str(saved_evidence), use_container_width=True)
            else:
                st.warning("Annotated evidence is unavailable; re-run this detection before filing.")
    with facts_col:
        st.write(f"**Severity:** {detection.get('severity') or 'N/A'}")
        st.write(f"**Confidence:** {detection.get('confidence')}")
        st.write(f"**Source:** {detection.get('source_type') or 'N/A'}")
        st.write(f"**Road condition:** {detection.get('road_condition') or 'N/A'}")
        st.write(f"**Risk level:** {detection.get('risk_level') or 'N/A'}")
        coordinates = (
            f"{detection['latitude']}, {detection['longitude']}"
            if detection.get("latitude") is not None and detection.get("longitude") is not None
            else "Unavailable"
        )
        st.write(f"**Coordinates:** {coordinates}")
        st.write(f"**Location source:** {detection.get('location_source') or 'N/A'}")

    possible_duplicates = possible_duplicates_for_detection(detection)
    if possible_duplicates:
        section_header(
            "Possible duplicate reports",
            "Nearby active complaints are shown for review. They are never auto-rejected.",
        )
        for duplicate in possible_duplicates:
            st.markdown(
                f"**{duplicate['complaint_id']}** · {duplicate['title']} · "
                f"{duplicate['status']} · {duplicate['distance_km']} km away"
            )
            st.caption(duplicate["reason"])

    with st.form("complaint_submission_form"):
        complaint_title = st.text_input(
            "Complaint title",
            value=default_complaint_title(detection),
        )
        complaint_description = st.text_area(
            "Complaint details",
            value=default_complaint_description(detection),
            height=220,
        )
        detail_col_1, detail_col_2, detail_col_3 = st.columns(3)
        with detail_col_1:
            road_name = st.text_input("Road / area")
        with detail_col_2:
            city = st.text_input("City")
        with detail_col_3:
            state = st.text_input("State")
        priority_choice = st.selectbox(
            "Priority",
            ("Auto (rule-based)", "Normal", "High", "Low"),
            help=(
                "Rule-based priority uses severity, confidence, pothole count, "
                "similar verified reports, and location quality. It is not an AI prediction."
            ),
        )
        priority = "auto" if priority_choice.startswith("Auto") else priority_choice
        allow_duplicate = (
            st.checkbox("This report is genuinely different; continue anyway")
            if possible_duplicates
            else True
        )
        submitted = st.form_submit_button("Submit Complaint")
        if submitted:
            try:
                complaint = file_complaint(
                    actor=user,
                    detection_id=detection["detection_id"],
                    title=complaint_title,
                    description=complaint_description,
                    road_name=road_name,
                    city=city,
                    state=state,
                    priority=priority,
                    annotated_image_bytes=evidence_bytes,
                    original_media_bytes=(
                        studio_result.get("original_media") if studio_result else None
                    ),
                    original_media_type=(
                        studio_result.get("original_media_type", "image") if studio_result else "image"
                    ),
                    allowed_session_ids=session_ids,
                    allow_duplicate=allow_duplicate,
                )
                st.success(f"Complaint {complaint['complaint_id']} submitted for review.")
            except (ComplaintServiceError, ComplaintAuthorizationError, ValueError, PermissionError) as exc:
                st.error(str(exc))

    section_header("Your complaints", "Complaints filed from your AI detections.")
    complaints = list_user_complaints(user["id"], limit=50)
    if not complaints:
        st.info("You have not filed any complaints yet.")
    else:
        for item in complaints:
            st.markdown(
                f"**{item['title']}** · {item['status']} · {item['priority']} · {item['complaint_id']}"
            )
            st.caption(
                f"Detection: {item['detection_id']} · Submitted: {item['created_at']}"
            )
    render_footer()
    st.stop()


# ╔══════════════════════════════════════════════════════════════════════════════╗
#   PAGE ▸ HOME
# ╚══════════════════════════════════════════════════════════════════════════════╝
if page == "home":
    st.markdown("""
    <section class="pp-home-hero">
      <div class="pp-hero-copy">
        <div class="pp-hero-kicker"><span class="pp-brand-mark"></span> AI-POWERED ROAD INTELLIGENCE</div>
        <h1>Smarter Roads.<br><span>Safer Journeys.</span></h1>
        <div class="pp-hero-tagline">RoadGuard AI turns road images, dashcam footage, and live camera streams into clear pothole detections, severity insights, and driver-ready safety alerts.</div>
        <p>Detect hazards. Understand risk. Move with confidence.</p>
      </div>
      <div class="pp-hero-visual" aria-hidden="true">
        <div class="pp-visual-label pp-visual-label-top"><span></span> COMPUTER VISION · ILLUSTRATION</div>
        <svg viewBox="0 0 540 380" role="presentation">
          <defs>
            <linearGradient id="roadFill" x1="0" x2="1" y1="0" y2="1">
              <stop offset="0" stop-color="#16354A"/>
              <stop offset="1" stop-color="#080F1C"/>
            </linearGradient>
            <linearGradient id="roadGlow" x1="0" x2="1">
              <stop offset="0" stop-color="#14B8A6" stop-opacity=".04"/>
              <stop offset=".5" stop-color="#2DD4BF" stop-opacity=".26"/>
              <stop offset="1" stop-color="#14B8A6" stop-opacity=".04"/>
            </linearGradient>
          </defs>
          <path d="M183 32h174l164 323H19z" fill="url(#roadFill)" stroke="rgba(148,163,184,.28)" stroke-width="2"/>
          <path d="M267 42 244 354M273 42l23 312" stroke="#94A3B8" stroke-opacity=".62" stroke-width="2" stroke-dasharray="18 17"/>
          <path d="M183 32 19 355M357 32l164 323" stroke="#64748B" stroke-opacity=".55" stroke-width="2"/>
          <path d="M111 230h320" stroke="url(#roadGlow)" stroke-width="66"/>
          <path d="M111 230h320" stroke="#2DD4BF" stroke-opacity=".34" stroke-width="1" stroke-dasharray="4 7"/>
          <g fill="#080F1C" stroke="#2DD4BF" stroke-width="2">
            <path d="m190 254 18-9 13 7-4 15-21 4-9-7z"/>
            <path d="m342 177 13-7 11 5-2 12-17 4-8-6z"/>
            <path d="m280 302 12-6 10 5-2 10-14 3-7-5z"/>
          </g>
          <g fill="none" stroke="#2DD4BF" stroke-width="1.5">
            <path d="M175 232h54v52h-54z"/>
            <path d="M329 155h48v43h-48z"/>
            <path d="M269 282h45v38h-45z"/>
          </g>
          <g fill="#2DD4BF" font-family="monospace" font-size="10">
            <text x="176" y="225">POTHOLE 01</text>
            <text x="329" y="148">SCAN ACTIVE</text>
            <text x="269" y="275">RISK ZONE</text>
          </g>
          <circle cx="270" cy="210" r="118" fill="none" stroke="#14B8A6" stroke-opacity=".16"/>
          <circle cx="270" cy="210" r="88" fill="none" stroke="#2DD4BF" stroke-opacity=".12"/>
        </svg>
        <div class="pp-visual-label pp-visual-label-bottom"><span></span> ANNOTATION PREVIEW <b>ILLUSTRATIVE</b></div>
      </div>
    </section>
    """, unsafe_allow_html=True)
    hero_action_col_1, hero_action_col_2, _ = st.columns([1, 1, 3])
    with hero_action_col_1:
        navigate_button(
            "◈ Start Detection",
            "demo",
            key="home_start_detection",
            use_container_width=True,
            button_type="primary",
        )
    with hero_action_col_2:
        navigate_button(
            "Explore Project ↗",
            "about",
            key="home_explore_project",
            use_container_width=True,
        )

    section_header(
        "Platform highlights",
        "The core capabilities available in this application.",
        eyebrow="AT A GLANCE",
    )
    st.markdown("""
    <div class="pp-highlight-grid">
      <article class="pp-highlight-card"><span class="pp-highlight-icon">◈</span><h3>AI-Powered Detection</h3><p>YOLO vision identifies road potholes from your input.</p></article>
      <article class="pp-highlight-card"><span class="pp-highlight-icon">▧</span><h3>Multiple Input Modes</h3><p>Work with images, videos, or a live webcam stream.</p></article>
      <article class="pp-highlight-card"><span class="pp-highlight-icon">⌁</span><h3>Severity &amp; Risk Insights</h3><p>Review severity labels and road-condition guidance.</p></article>
      <article class="pp-highlight-card"><span class="pp-highlight-icon">◉</span><h3>Real-Time Alerts</h3><p>Audio and visual warnings support safer decisions.</p></article>
    </div>
    """, unsafe_allow_html=True)

    section_header(
        "Platform at a glance",
        "Counts are based on saved detection history and completed sessions.",
        eyebrow="SAVED ACTIVITY",
    )
    saved_records = filter_detection_history(limit=10000)
    saved_stats = history_statistics(saved_records)
    saved_sessions = list_session_summaries(limit=10000)
    completed_sessions = [
        session for session in saved_sessions if session.get("status") == "completed"
    ]
    image_sessions = sum(
        session.get("source_type") == "Image" for session in completed_sessions
    )
    video_sessions = sum(
        session.get("source_type") == "Video" for session in completed_sessions
    )
    metric_columns = st.columns(4)
    metric_columns[0].metric(
        "Total potholes detected",
        f"{saved_stats['total']:,}" if saved_stats["total"] else "No data yet",
    )
    metric_columns[1].metric(
        "Images processed",
        f"{image_sessions:,}" if image_sessions else "No data yet",
    )
    metric_columns[2].metric(
        "Videos processed",
        f"{video_sessions:,}" if video_sessions else "No data yet",
    )
    metric_columns[3].metric(
        "Detection system",
        "Available" if model is not None else "Unavailable",
    )
    st.caption("Counts use the latest 10,000 saved detection records and completed sessions; unsaved activity is not counted.")

    section_header(
        "Choose your input mode",
        "Open Detection Studio with the source you want to analyze.",
        eyebrow="DETECTION INPUTS",
    )
    detection_modes = [
        {
            "icon": "▧",
            "title": "Image Detection",
            "description": "Upload a road photo and inspect annotated detections.",
            "cta": "Analyze an Image",
            "radio": "📸  Image Detection",
        },
        {
            "icon": "▣",
            "title": "Video Detection",
            "description": "Process dashcam footage frame by frame.",
            "cta": "Analyze a Video",
            "radio": "🎬  Video Detection",
        },
        {
            "icon": "◎",
            "title": "Webcam Detection",
            "description": "Run live detection on a connected camera.",
            "cta": "Start Webcam",
            "radio": "📷  Webcam Detection",
        },
    ]

    def _open_detection_mode(mode_label: str) -> None:
        st.session_state["detection_mode"] = mode_label
        navigate("demo")

    mode_columns = st.columns(3)
    for mode_column, mode in zip(mode_columns, detection_modes):
        with mode_column:
            st.markdown(
                f"""
                <article class="pp-input-card">
                  <span class="pp-input-icon">{mode["icon"]}</span>
                  <h3>{mode["title"]}</h3>
                  <p>{mode["description"]}</p>
                </article>
                """,
                unsafe_allow_html=True,
            )
            st.button(
                mode["cta"],
                key=f"home_mode_{mode['title'].split()[0].lower()}",
                use_container_width=True,
                on_click=lambda label=mode["radio"]: _open_detection_mode(label),
            )

    section_header(
        "Built for safer roads",
        "A practical computer-vision workflow, from visual input to driver-ready insights.",
        eyebrow="CAPABILITIES",
    )
    st.markdown("""
    <div class="pp-capabilities-grid">
      <article class="pp-capability-card"><span class="pp-capability-icon">◈</span><h3>AI Pothole Detection</h3><p>YOLO model identifies potholes and returns confidence-scored boxes.</p><span class="pp-feature-state">IMPLEMENTED</span></article>
      <article class="pp-capability-card"><span class="pp-capability-icon">▧</span><h3>Image Analysis</h3><p>Analyze a still road image and inspect annotated detection results.</p><span class="pp-feature-state">IMPLEMENTED</span></article>
      <article class="pp-capability-card"><span class="pp-capability-icon">▣</span><h3>Video Analysis</h3><p>Process uploaded footage frame by frame, with optional synchronized GPS tracks.</p><span class="pp-feature-state">IMPLEMENTED</span></article>
      <article class="pp-capability-card"><span class="pp-capability-icon">◎</span><h3>Webcam Detection</h3><p>Run a live host-camera stream with an on-screen analysis dashboard.</p><span class="pp-feature-state">IMPLEMENTED</span></article>
      <article class="pp-capability-card"><span class="pp-capability-icon">⌁</span><h3>Severity Classification</h3><p>Derive Minor, Moderate, and Severe labels from relative bounding-box area.</p><span class="pp-feature-state">IMPLEMENTED</span></article>
      <article class="pp-capability-card"><span class="pp-capability-icon">◉</span><h3>Road Condition Analysis</h3><p>Show road condition, recommended speed, risk, and contextual warnings.</p><span class="pp-feature-state">IMPLEMENTED</span></article>
      <article class="pp-capability-card"><span class="pp-capability-icon">▤</span><h3>Detection Analytics</h3><p>Review saved history, GPS-tagged detections, maps, and session summaries.</p><span class="pp-feature-state">IMPLEMENTED</span></article>
    </div>
    """, unsafe_allow_html=True)

    section_header(
        "From road input to safety insight",
        "The same detection pipeline powers still images, uploaded videos, and webcam frames.",
        eyebrow="HOW IT WORKS",
    )
    st.markdown("""
    <div class="pp-workflow">
      <div class="pp-workflow-step"><span>01</span><b>Upload Image, Video, or Go Live</b><small>Choose your road input source</small></div>
      <div class="pp-workflow-step"><span>02</span><b>YOLO AI Detection</b><small>Locate potholes with confidence-scored boxes</small></div>
      <div class="pp-workflow-step"><span>03</span><b>Safety Insight</b><small>Review severity, road risk, and warnings</small></div>
    </div>
    """, unsafe_allow_html=True)

    section_header(
        "System status",
        "Live availability from this application session.",
        eyebrow="HEALTH CHECK",
    )
    runtime_running = st.runtime.exists()
    detection_module_ready = callable(run_analysis) and callable(classify_severity)
    status_columns = st.columns(3)
    with status_columns[0]:
        metric_card(
            "Application",
            "Running" if runtime_running else "Initializing",
            "Streamlit runtime status",
            tone="green" if runtime_running else "amber",
        )
    with status_columns[1]:
        metric_card(
            "Detection module",
            "Available" if detection_module_ready else "Unavailable",
            "Severity and road-analysis functions",
            tone="green" if detection_module_ready else "red",
        )
    with status_columns[2]:
        metric_card(
            "YOLO model",
            "Available" if model is not None else "Unavailable",
            "Loaded and ready for inference" if model is not None else "Check the model file and server logs",
            tone="green" if model is not None else "red",
        )

    section_header(
        "Why RoadGuard AI",
        "Built to make road hazard analysis clear and actionable.",
        eyebrow="BENEFITS",
    )
    st.markdown("""
    <div class="pp-why-grid">
      <article class="pp-why-card"><span class="pp-highlight-icon">◈</span><h3>Clear Detections</h3><p>See where potholes are with annotated bounding boxes.</p></article>
      <article class="pp-why-card"><span class="pp-highlight-icon">⌁</span><h3>Useful Risk Context</h3><p>Understand severity and road-condition guidance.</p></article>
      <article class="pp-why-card"><span class="pp-highlight-icon">▧</span><h3>Flexible Inputs</h3><p>Use the source that fits your situation.</p></article>
      <article class="pp-why-card"><span class="pp-highlight-icon">◉</span><h3>Safer Decisions</h3><p>Turn analysis into practical driving awareness.</p></article>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <section class="pp-home-cta">
      <div><span class="pp-eyebrow">YOUR NEXT DRIVE, BETTER INFORMED</span>
        <h2>Make Every Journey Safer</h2>
        <p>Open Detection Studio to analyze a road image, video, or webcam stream.</p>
      </div>
    </section>
    """, unsafe_allow_html=True)
    navigate_button(
        "Open Detection Studio →",
        "demo",
        key="home_open_detection_studio",
        button_type="primary",
    )
    render_footer()


# ╔══════════════════════════════════════════════════════════════════════════════╗
#   PAGE ▸ LIVE DEMO
# ╚══════════════════════════════════════════════════════════════════════════════╝
elif page == "demo":

    studio_status = "MODEL READY" if model is not None else "MODEL UNAVAILABLE"
    studio_status_class = "pp-studio-online" if model is not None else "pp-studio-offline"
    st.markdown(f"""
    <section class="pp-studio-header">
      <div>
        <div class="pp-eyebrow">COMPUTER VISION WORKSPACE</div>
        <h1>AI Detection Studio</h1>
        <p>Analyze road surfaces and identify potholes using computer vision.</p>
      </div>
      <div class="pp-studio-status {studio_status_class}">
        <span></span>{studio_status}
      </div>
    </section>
    """, unsafe_allow_html=True)

    if model is None:
        st.markdown(
            '<div class="model-warn">⚠️ <strong>Model not loaded.</strong> '
            'Place <code>best.pt</code> in the project root and restart.</div>',
            unsafe_allow_html=True)

    c1, c2 = st.columns([2.4, 1])
    st.markdown('<div id="detection-workspace"></div>', unsafe_allow_html=True)
    with c1:
        step_heading("Step 1 · Detection mode", "Choose an input source")
        mode = st.radio(
            "Detection mode",
            ["📸  Image Detection", "🎬  Video Detection", "📷  Webcam Detection"],
            captions=[
                "Inspect a still road image",
                "Analyze uploaded road footage",
                "Use the server-connected camera",
            ],
            horizontal=True,
            key="detection_mode",
            label_visibility="collapsed",
        )
    with c2:
        confidence = st.slider(
            "🎯  Confidence",
            0.10,
            1.00,
            0.25,
            0.05,
            format="%.2f",
            help="Minimum model confidence for a pothole detection.",
        )

    gps_location = render_gps_capture()
    if gps_location is not None:
        st.session_state.gps_location = gps_location
    gps_location = st.session_state.get("gps_location")
    if gps_location is not None:
        st.caption(
            "Location is the camera/device position at capture time; it may not "
            "be the exact position of a pothole visible ahead."
        )
    st.markdown("<hr class='pp-divider' style='margin:.8rem 0'>", unsafe_allow_html=True)

    _LL = '<p class="col-label">📷 Detection Output</p>'
    _RL = '<p class="col-label">📊 Analysis &amp; Decision</p>'
    _SEV_LEGEND = (
        '<div style="height:100%;display:flex;align-items:center;justify-content:center;">'
        '<div style="display:flex;align-items:center;gap:22px;'
        'background:#222226;border:1px solid #222;border-radius:12px;'
        'padding:14px 28px;font-size:.88rem;font-weight:700;">'
        '<span style="color:#22c55e;">■ &nbsp;Minor</span>'
        '<span style="color:#f59e0b;">■ &nbsp;Moderate</span>'
        '<span style="color:#ef4444;">■ &nbsp;Severe</span>'
        '</div></div>'
    )

    # ══════════════════════════════════════════════════════════════════════════
    #   IMAGE MODE
    # ══════════════════════════════════════════════════════════════════════════
    if "Image" in mode:
        st.markdown(
            '<div class="pp-workspace-heading"><div><span class="pp-eyebrow">IMAGE WORKSPACE</span>'
            '<h2>Analyze a road image</h2><p>Upload a clear JPG or PNG frame to inspect pothole locations.</p>'
            '</div><span class="pp-workspace-icon">▧</span></div>',
            unsafe_allow_html=True,
        )
        with st.container(border=True):
            st.markdown(
                '<div class="pp-upload-title">Drop in a road image to get started</div>'
                '<div class="pp-upload-hint">Supported formats: JPG, JPEG, PNG</div>',
                unsafe_allow_html=True,
            )
            uploaded = st.file_uploader(
                "Choose a road image",
                type=["jpg", "jpeg", "png"],
                key="image_upload",
                help="Use a clear image with the road surface visible.",
                label_visibility="collapsed",
            )
            associate_image_gps = st.checkbox(
                "Manually associate the current GPS location with this image",
                value=False,
                help="This is opt-in and uses the location captured above; it is not automatic.",
            )
            image_file_key = (
                getattr(uploaded, "file_id", f"{uploaded.name}:{uploaded.size}")
                if uploaded
                else None
            )
            image_request_key = (
                f"{image_file_key}:{confidence}:"
                f"{associate_image_gps}:"
                f"{gps_location.timestamp if associate_image_gps and gps_location else ''}"
                if uploaded
                else None
            )
            image_already_analyzed = (
                image_request_key is not None
                and st.session_state.last_img_request_key == image_request_key
            )
            image_action_col, image_clear_col, _ = st.columns([1.2, 1, 4])
            with image_action_col:
                analyze_image = st.button(
                    "Analyze Image",
                    key="analyze_image",
                    type="primary",
                    disabled=uploaded is None or model is None or image_already_analyzed,
                    help="Run the existing pothole detector on the uploaded image.",
                )
            with image_clear_col:
                st.button(
                    "Clear Image",
                    key="clear_image",
                    on_click=_clear_image_workspace,
                    disabled=uploaded is None,
                )
            if uploaded:
                st.caption(f"{uploaded.name} · {_format_file_size(uploaded.size)}")

        if uploaded and st.session_state.get("last_img_file_key") != image_file_key:
            st.session_state.last_analysis = None
            st.session_state.last_frame = None
            st.session_state.last_img_name = uploaded.name
            st.session_state.last_img_file_key = image_file_key
            st.session_state.last_img_request_key = None
            st.session_state.studio_result = None
        elif not uploaded and st.session_state.last_img_name is not None:
            st.session_state.last_img_name = None
            st.session_state.last_img_file_key = None
            st.session_state.last_img_request_key = None

        left, right = st.columns([1, 1], gap="large")
        with left:
            st.markdown(_LL, unsafe_allow_html=True)
            frame_ph = st.empty()
        with right:
            st.markdown(_RL, unsafe_allow_html=True)
            dash_ph = st.empty()
            if st.session_state.last_analysis is None:
                render_dashboard(_IDLE, ph=dash_ph)

        if uploaded and not analyze_image:
            if (
                st.session_state.last_img_name == uploaded.name
                and st.session_state.last_img_request_key == image_request_key
                and st.session_state.last_analysis is not None
                and st.session_state.last_frame is not None
            ):
                frame_ph.image(
                    st.session_state.last_frame,
                    channels="BGR",
                    use_container_width=True,
                )
                render_dashboard(st.session_state.last_analysis, ph=dash_ph)
            else:
                frame_ph.image(uploaded.getvalue(), use_container_width=True)
                render_dashboard(_IDLE, ph=dash_ph)
        elif not uploaded:
            frame_ph.markdown(
                '<div class="pp-empty-workspace"><span>▧</span>'
                '<strong>Your image preview will appear here</strong>'
                '<small>Choose a JPG or PNG image above.</small></div>',
                unsafe_allow_html=True,
            )
            render_dashboard(_IDLE, ph=dash_ph)

        if analyze_image and uploaded and model:
            raw  = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
            img  = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            h, w = img.shape[:2]
            if w > 1100:
                img = cv2.resize(img, (1100, int(h * 1100 / w)))
                h, w = img.shape[:2]

            with st.spinner("Running detection…"):
                t0      = time.time()
                results = predict_frame(img, confidence)
                elapsed = time.time() - t0
            fps_val = 1.0 / max(elapsed, 1e-4)

            # ── SINGLE decision call ──────────────────────────────────────────
            detections = yolo_boxes_to_detections(results[0].boxes, h, w)
            analysis   = run_analysis(detections)
            # ─────────────────────────────────────────────────────────────────

            annotated = draw_boxes(img, analysis, fps_val, confidence)

            with frame_ph.container():
                st.image(annotated, channels="BGR", use_container_width=True)
                st.markdown(
                    f'<div style="display:flex;gap:8px;margin-top:6px;flex-wrap:wrap;">'
                    f'<span class="fps-tag">⚡ {fps_val:.1f} FPS</span>'
                    f'<span class="fps-tag">⏱ {elapsed*1000:.0f} ms</span>'
                    f'<span class="fps-tag">🎯 Conf: {confidence:.2f}</span>'
                    f'</div>', unsafe_allow_html=True)

            render_dashboard(analysis, ph=dash_ph)

            st.session_state.last_frame    = annotated
            st.session_state.last_analysis = analysis
            st.session_state.last_img_request_key = image_request_key
            st.session_state.studio_result = DetectionResult(
                source_type="Image",
                filename=uploaded.name,
                counts={
                    "total": analysis.summary.total,
                    "minor": analysis.summary.minor,
                    "moderate": analysis.summary.moderate,
                    "severe": analysis.summary.severe,
                },
                analysis=analysis,
                confidence_average=_average_confidence(analysis.summary.detections),
                confidence_count=len(analysis.summary.detections),
                processing_seconds=elapsed,
                processing_fps=fps_val,
                frame_count=1,
                original_media=uploaded.getvalue(),
                original_media_type="image",
                annotated_image=_encode_result_frame(annotated),
                annotated_filename=f"{Path(uploaded.name).stem}-annotated.png",
                detection_ids=[],
            )

            play_alert(analysis.condition)

            image_location = gps_location if associate_image_gps else None
            image_event_key = (
                f"{uploaded.name}:{uploaded.size}:{confidence}:"
                f"{associate_image_gps}:{image_location.timestamp if image_location else ''}"
            )
            if st.session_state.last_img_event_key != image_event_key:
                st.session_state.active_image_session_id = str(uuid4())
                start_session(
                    st.session_state.active_image_session_id,
                    "Image",
                    original_filename=uploaded.name,
                )
                if detections:
                    image_events = record_pothole_events(
                        detections, "Image", image_location,
                        st.session_state.pothole_events,
                        road_condition=analysis.condition,
                        recommended_speed_kmh=analysis.speed_kmh,
                        session_id=st.session_state.active_image_session_id,
                        location_source="Manually associated location" if image_location else "Unavailable",
                        original_filename=uploaded.name,
                        original_image_reference=uploaded.name,
                        throttle=False,
                    )
                    st.session_state.studio_detection_ids = [
                        event["detection_id"] for event in image_events
                    ]
                    st.session_state.studio_result["detection_ids"] = (
                        st.session_state.studio_detection_ids
                    )
                finalize_session(
                    st.session_state.active_image_session_id,
                    frame_count=1,
                    road_condition=analysis.condition,
                    risk_level={
                        "Good": "low",
                        "Moderate": "medium",
                        "Poor": "high",
                    }[analysis.condition],
                    recommended_speed_kmh=analysis.speed_kmh,
                )
                st.session_state.last_img_event_key = image_event_key
            elif not associate_image_gps:
                st.session_state.last_img_event_key = None

        elif uploaded and model is None:
            frame_ph.markdown(
                '<div class="model-warn">Model not loaded.</div>',
                unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════════════════════
    #   VIDEO MODE
    # ══════════════════════════════════════════════════════════════════════════
    elif "Video" in mode:
        st.markdown(
            '<div class="pp-workspace-heading"><div><span class="pp-eyebrow">VIDEO WORKSPACE</span>'
            '<h2>Review road footage</h2><p>Upload a dashcam clip and analyze its frames.</p>'
            '</div><span class="pp-workspace-icon">▣</span></div>',
            unsafe_allow_html=True,
        )
        with st.container(border=True):
            st.markdown(
                '<div class="pp-upload-title">Upload a road or dashcam video</div>'
                '<div class="pp-upload-hint">Supported formats: MP4, AVI, MOV · Optional synchronized GPX / CSV track</div>',
                unsafe_allow_html=True,
            )
            vid_up = st.file_uploader(
                "Choose a road video",
                type=["mp4", "avi", "mov"],
                key="video_upload",
                help="Longer videos take more time to process.",
                label_visibility="collapsed",
            )
            if vid_up:
                st.caption(f"{vid_up.name} · {_format_file_size(vid_up.size)}")
                if vid_up.name.lower().endswith(".mp4"):
                    st.video(vid_up.getvalue())

        vid_key = (
            getattr(vid_up, "file_id", f"{vid_up.name}_{vid_up.size}")
            if vid_up
            else None
        )
        new_file = bool(vid_up and st.session_state.get("last_vid_key") != vid_key)
        if new_file:
            st.session_state.vid_bytes = vid_up.getvalue()
            st.session_state.last_vid_key = vid_key
            st.session_state.last_vid_name = vid_up.name
            st.session_state.studio_result = None
            st.session_state.active_video_session_id = None
            st.session_state.last_analysis = None
            st.session_state.last_frame = None
            st.session_state.prev_condition = None
            st.session_state.vid_processed = False
            st.session_state.video_processing = False
            st.session_state.frame_summaries = []
            st.session_state.vid_stopped_by_user = False
            st.session_state.vid_duration_sec = 0
            st.session_state.risk_gps_points = []
            st.session_state.vid_worst_frame = 0
            st.session_state.vid_worst_seen = "Good"
            st.session_state.vid_acc = {"total": 0, "minor": 0, "moderate": 0, "severe": 0}
            st.session_state.vid_frames_processed = 0
            st.session_state.vid_frames_potholes = 0

        action_col, clear_col, _ = st.columns([1.2, 1, 4])
        with action_col:
            analyze_video = st.button(
                "Analyze Video",
                key="analyze_video",
                type="primary",
                disabled=vid_up is None or model is None or st.session_state.vid_processed,
                help="Process the uploaded video with the existing frame-by-frame detector.",
            )
        with clear_col:
            st.button(
                "Clear Video",
                key="clear_video",
                on_click=_clear_video_workspace,
                disabled=vid_up is None,
            )
        if vid_up and not st.session_state.vid_processed and not analyze_video:
            st.caption("Video analysis starts only after you select Analyze Video.")

        left, right = st.columns([1, 1], gap="large")
        with left:
            st.markdown(_LL, unsafe_allow_html=True)
            frame_ph = st.empty()
            perf_ph  = st.empty()
        with right:
            st.markdown(_RL, unsafe_allow_html=True)
            dash_ph = st.empty()
            if st.session_state.last_analysis is not None:
                render_dashboard(st.session_state.last_analysis, ph=dash_ph)
            else:
                render_dashboard(_IDLE, ph=dash_ph)

        if st.session_state.vid_processed and st.session_state.last_frame is not None:
            frame_ph.image(
                st.session_state.last_frame,
                channels="BGR",
                use_container_width=True,
            )
        elif not vid_up:
            frame_ph.markdown(
                '<div class="pp-empty-workspace"><span>▣</span>'
                '<strong>Your video preview will appear here</strong>'
                '<small>Choose an MP4, AVI, or MOV file above.</small></div>',
                unsafe_allow_html=True,
            )
        elif not st.session_state.vid_processed and not analyze_video:
            frame_ph.markdown(
                '<div class="pp-empty-workspace"><span>◷</span>'
                '<strong>Ready to analyze</strong>'
                '<small>Annotated frames appear here after you start analysis.</small></div>',
                unsafe_allow_html=True,
            )

        if vid_up and model:
            st.info(
                "Uploaded video events are not GPS-tagged. A synchronized GPS "
                "track is required for frame-level location association."
            )
            track_col, offset_col, gap_col, accuracy_col = st.columns([1.4, 1, 1, 1])
            with track_col:
                gps_track_up = st.file_uploader(
                    "Optional GPX / CSV GPS track",
                    type=["gpx", "csv"],
                    key="video_gps_track",
                )
            with offset_col:
                track_offset = st.number_input(
                    "Track-to-video offset (seconds)",
                    min_value=-86400.0,
                    max_value=86400.0,
                    value=0.0,
                    step=0.1,
                    help="Positive offset if the track starts after the video.",
                )
            with gap_col:
                track_max_gap = st.number_input(
                    "Maximum track gap (seconds)",
                    min_value=0.1,
                    max_value=300.0,
                    value=2.0,
                    step=0.1,
                )
            with accuracy_col:
                track_max_accuracy = st.number_input(
                    "Maximum track accuracy (meters)",
                    min_value=1.0,
                    max_value=10000.0,
                    value=50.0,
                    step=1.0,
                )

            if gps_track_up:
                track_key = f"{gps_track_up.name}:{gps_track_up.size}"
                if st.session_state.get("gps_track_key") != track_key:
                    try:
                        if gps_track_up.name.lower().endswith(".gpx"):
                            track = parse_gpx(gps_track_up.getvalue())
                        else:
                            track = parse_csv_track(gps_track_up.getvalue())
                        st.session_state.gps_track = track
                        st.session_state.gps_track_key = track_key
                        st.success(
                            f"GPS track loaded: {len(track.points)} validated points."
                        )
                    except (ValueError, KeyError, TypeError) as exc:
                        st.session_state.gps_track = None
                        st.session_state.gps_track_key = None
                        st.error(f"GPS track could not be loaded: {exc}")
            else:
                st.session_state.gps_track = None
                st.session_state.gps_track_key = None

            stop_col, _ = st.columns([1, 5])
            with stop_col:
                if analyze_video:
                    st.session_state.video_processing = True
                stop_video = st.button(
                    "⏹  Stop",
                    key="stop_vid",
                    disabled=not st.session_state.video_processing,
                )

            if stop_video:
                st.session_state.vid_stopped_by_user = True

            if analyze_video and not st.session_state.get("vid_processed", False):
                st.session_state.active_video_session_id = str(uuid4())
                start_session(
                    st.session_state.active_video_session_id,
                    "Video",
                    original_filename=vid_up.name,
                )
                vid_bytes = st.session_state.get("vid_bytes", b"")
                if not vid_bytes:
                    st.error("Video file could not be read. Please re-upload.")
                    st.stop()

                tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                tfile.write(vid_bytes); tfile.close()
                cap = cv2.VideoCapture(tfile.name)

                vid_fps        = cap.get(cv2.CAP_PROP_FPS) or 25.0
                vid_total_frm  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                real_duration  = round(vid_total_frm / max(vid_fps, 1.0))
                st.session_state.vid_duration_sec = real_duration
                video_progress = (
                    st.progress(0.0, text="Preparing video frames…")
                    if vid_total_frm > 0
                    else None
                )

                acc = {"total": 0, "minor": 0, "moderate": 0, "severe": 0}
                confidence_total = 0.0
                confidence_count = 0
                video_result_analysis = None
                frames_with_potholes = 0
                video_recent_events: list[dict] = []
                video_detection_ids: list[str] = []
                worst_seen      = "Good"
                worst_frame_idx = 0
                frame_idx       = 0
                frames_processed = 0
                video_processing_started = time.time()

                while cap.isOpened():
                    if st.session_state.get("vid_stopped_by_user", False):
                        break

                    ret, frame = cap.read()
                    if not ret:
                        break

                    frame_idx += 1
                    h, w = frame.shape[:2]
                    if w > 1100:
                        frame = cv2.resize(frame, (1100, int(h * 1100 / w)))
                        h, w  = frame.shape[:2]

                    t0      = time.time()
                    results = predict_frame(frame, confidence)
                    fps_val = 1.0 / max(time.time() - t0, 1e-4)

                    frame_dets     = yolo_boxes_to_detections(results[0].boxes, h, w)
                    frame_analysis = run_analysis(frame_dets)
                    fs             = frame_analysis.summary
                    frames_processed += 1
                    confidence_total += sum(
                        detection.confidence for detection in frame_dets
                    )
                    confidence_count += len(frame_dets)
                    if video_progress is not None:
                        progress = min(frames_processed / vid_total_frm, 1.0)
                        video_progress.progress(
                            progress,
                            text=f"Processing frame {frames_processed} of {vid_total_frm}",
                        )

                    acc["total"]    += fs.total
                    acc["minor"]    += fs.minor
                    acc["moderate"] += fs.moderate
                    acc["severe"]   += fs.severe
                    if fs.total > 0:
                        frames_with_potholes += 1

                    fc = frame_analysis.condition
                    if fc == "Poor" and worst_seen != "Poor":
                        worst_seen = "Poor"; worst_frame_idx = frame_idx
                    elif fc == "Moderate" and worst_seen == "Good":
                        worst_seen = "Moderate"; worst_frame_idx = frame_idx
                    if video_result_analysis is None or worst_frame_idx == frame_idx:
                        video_result_analysis = frame_analysis

                    st.session_state.vid_acc             = acc.copy()
                    st.session_state.vid_frames_processed = frames_processed
                    st.session_state.vid_frames_potholes = frames_with_potholes
                    st.session_state.vid_worst_frame     = worst_frame_idx
                    st.session_state.vid_worst_seen      = worst_seen

                    annotated = draw_boxes(frame, frame_analysis, fps_val, confidence)

                    if frame_dets:
                        video_timestamp = frame_idx / max(vid_fps, 1.0)
                        video_location = None
                        video_location_source = "Unavailable"
                        gps_track = st.session_state.get("gps_track")
                        if isinstance(gps_track, GpsTrack):
                            track_point = gps_track.location_at(
                                video_timestamp + float(track_offset),
                                float(track_max_gap),
                            )
                            if track_point is not None:
                                if (
                                    track_point.accuracy_m is not None
                                    and track_point.accuracy_m > float(track_max_accuracy)
                                ):
                                    track_point = None
                            if track_point is not None:
                                video_location = GpsLocation(
                                    latitude=track_point.latitude,
                                    longitude=track_point.longitude,
                                    accuracy_m=track_point.accuracy_m,
                                    timestamp=track_point.timestamp_iso,
                                )
                                video_location_source = "Imported GPS track"
                        video_events = record_pothole_events(
                            frame_dets,
                            "Video",
                            video_location,
                            video_recent_events,
                            road_condition=frame_analysis.condition,
                            recommended_speed_kmh=frame_analysis.speed_kmh,
                            frame_number=frame_idx,
                            original_filename=vid_up.name,
                            video_timestamp_sec=video_timestamp,
                            location_source=video_location_source,
                            throttle=True,
                            session_id=st.session_state.active_video_session_id,
                        )
                        st.session_state.pothole_events.extend(video_events)
                        video_detection_ids.extend(
                            event["detection_id"] for event in video_events
                        )

                    frame_ph.image(annotated, channels="BGR", use_container_width=True)
                    perf_ph.markdown(
                        f'<div style="display:flex;gap:8px;margin-top:4px;flex-wrap:wrap;">'
                        f'<span class="fps-tag">⚡ {fps_val:.1f} FPS</span>'
                        f'<span class="fps-tag">⏱ {1/fps_val*1000:.0f} ms</span>'
                        f'<span class="fps-tag">🎯 Conf: {confidence:.2f}</span>'
                        f'</div>', unsafe_allow_html=True)

                    render_dashboard(frame_analysis, ph=dash_ph)
                    play_alert(frame_analysis.condition)

                    st.session_state.last_frame = annotated

                cap.release()
                try: os.unlink(tfile.name)
                except Exception: pass
                video_processing_seconds = time.time() - video_processing_started

                if st.session_state.get("vid_stopped_by_user", False):
                    st.session_state.vid_duration_sec = round(
                        frames_processed / max(vid_fps, 1.0))

                # Reset dashboard to idle — cumulative counts are session artefacts,
                # not the current road state after stopping.
                st.session_state.last_analysis = _IDLE
                st.session_state.vid_processed = True
                st.session_state.studio_result = DetectionResult(
                    source_type="Video",
                    filename=vid_up.name,
                    counts=acc.copy(),
                    analysis=video_result_analysis,
                    confidence_average=(
                        confidence_total / confidence_count
                        if confidence_count
                        else None
                    ),
                    confidence_count=confidence_count,
                    processing_seconds=(
                        video_processing_seconds if frames_processed else None
                    ),
                    processing_fps=(
                        frames_processed / video_processing_seconds
                        if frames_processed and video_processing_seconds > 0
                        else None
                    ),
                    frame_count=frames_processed,
                    original_media=vid_bytes,
                    original_media_type="video",
                    annotated_image=(
                        _encode_result_frame(st.session_state.last_frame)
                        if st.session_state.last_frame is not None
                        else None
                    ),
                    annotated_filename=f"{Path(vid_up.name).stem}-last-frame-annotated.png",
                    detection_ids=video_detection_ids,
                )
                st.session_state.studio_detection_ids = video_detection_ids

                finalize_session(
                    st.session_state.active_video_session_id,
                    frame_count=frames_processed,
                    road_condition=(
                        "Poor" if worst_seen == "Poor"
                        else "Moderate" if worst_seen == "Moderate"
                        else "Good"
                    ),
                    risk_level={
                        "Good": "low",
                        "Moderate": "medium",
                        "Poor": "high",
                    }[
                        "Poor" if worst_seen == "Poor"
                        else "Moderate" if worst_seen == "Moderate"
                        else "Good"
                    ],
                    recommended_speed_kmh=(
                        20 if worst_seen == "Poor"
                        else 40 if worst_seen == "Moderate"
                        else 60
                    ),
                )

                render_dashboard(_IDLE, ph=dash_ph)

                stopped = st.session_state.get("vid_stopped_by_user", False)
                done_c  = "#888" if stopped else "#22c55e"
                done_m  = "Stopped by user." if stopped else "✔ Video processing complete."
                st.markdown(
                    f'<p style="text-align:center;font-size:.8rem;color:{done_c};'
                    f'margin-top:.5rem;">{done_m}</p>',
                    unsafe_allow_html=True)

                st.session_state.video_processing = False
                st.rerun()

            if st.session_state.get("vid_processed", False):
                render_dashboard(_IDLE, ph=dash_ph)
                st.markdown(
                    '<p style="text-align:center;font-size:.8rem;color:#22c55e;'
                    'margin-top:.5rem;">✔ Video processing complete.</p>',
                    unsafe_allow_html=True)

        elif vid_up and model is None:
            st.markdown('<div class="model-warn">Model not loaded.</div>',
                        unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════════════════════
    #   WEBCAM MODE
    # ══════════════════════════════════════════════════════════════════════════
    elif "Webcam" in mode:
        st.markdown(
            '<div class="pp-workspace-heading"><div><span class="pp-eyebrow">LIVE CAMERA WORKSPACE</span>'
            '<h2>Inspect a live camera feed</h2>'
            '<p>Run the detector on a camera connected to the machine hosting this Streamlit app.</p>'
            '</div><span class="pp-workspace-icon">◉</span></div>',
            unsafe_allow_html=True)

        camera_status = (
            "CAPTURE ACTIVE"
            if st.session_state.run_webcam
            else "READY TO START"
        )
        camera_status_class = (
            "pp-studio-online"
            if st.session_state.run_webcam
            else "pp-studio-idle"
        )
        st.markdown(
            f'<div class="pp-camera-instructions"><div><strong>Camera access</strong>'
            '<span>This uses the host machine camera (OpenCV device 0), not the browser camera. '
            'Check that a camera is connected and that the Streamlit host has permission to use it.</span>'
            f'</div><div class="pp-studio-status {camera_status_class}"><span></span>{camera_status}</div></div>',
            unsafe_allow_html=True,
        )

        bc1, bc2, bc3 = st.columns([1, 1, 4])
        with bc1:
            if st.button(
                "▶  Start Webcam",
                key="start_wc",
                disabled=model is None or st.session_state.run_webcam,
                type="primary",
            ):
                if st.session_state.get("gps_location") is None:
                    st.warning(
                        "GPS is unavailable or outside the accuracy limit. "
                        "Webcam detection will continue without GPS-tagged events."
                    )
                else:
                    st.info("Webcam events will be associated with the captured live GPS location.")
                st.session_state.run_webcam = True
                st.session_state.studio_result = None
                st.session_state.prev_condition       = None
                st.session_state.last_analysis        = None
                st.session_state.last_frame           = None
                st.session_state.frame_summaries      = []
                st.session_state.vid_acc              = {"total": 0, "minor": 0, "moderate": 0, "severe": 0}
                st.session_state.vid_frames_processed = 0
                st.session_state.vid_frames_potholes  = 0
                st.session_state.vid_worst_seen       = "Good"
                st.session_state.vid_worst_frame      = 0
                st.session_state.vid_duration_sec     = 0
                st.session_state.risk_gps_points      = []
                st.session_state.active_webcam_session_id = str(uuid4())
                start_session(
                    st.session_state.active_webcam_session_id,
                    "Webcam",
                )
        with bc2:
            if st.button(
                "⏹  Stop Webcam",
                key="stop_wc",
                disabled=not st.session_state.run_webcam,
            ):
                st.session_state.run_webcam = False
        with bc3:
            st.markdown(_SEV_LEGEND, unsafe_allow_html=True)

        left, right = st.columns([1, 1], gap="large")
        with left:
            st.markdown(_LL, unsafe_allow_html=True)
            frame_ph = st.empty()
            perf_ph  = st.empty()
        with right:
            st.markdown(_RL, unsafe_allow_html=True)
            dash_ph = st.empty()
            if st.session_state.last_analysis is not None:
                render_dashboard(st.session_state.last_analysis, ph=dash_ph)
            else:
                render_dashboard(_IDLE, ph=dash_ph)

        if not st.session_state.run_webcam:
            frame_ph.markdown(
                '<div class="pp-empty-workspace"><span>◉</span>'
                '<strong>Live camera feed not started</strong>'
                '<small>Connect a camera to the Streamlit host and select Start Webcam.</small></div>',
                unsafe_allow_html=True,
            )
        if model is None:
            st.markdown(
                '<div class="model-warn">Model not loaded; webcam detection is unavailable.</div>',
                unsafe_allow_html=True,
            )

        if st.session_state.run_webcam and model:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.markdown(
                    '<div class="model-warn">❌ Camera not accessible.</div>',
                    unsafe_allow_html=True)
            else:
                wc_acc              = {"total": 0, "minor": 0, "moderate": 0, "severe": 0}
                wc_frames_processed = 0
                wc_frames_potholes  = 0
                wc_worst_seen       = "Good"
                wc_worst_frame      = 0
                webcam_result_analysis = None
                webcam_confidence_total = 0.0
                webcam_confidence_count = 0
                last_webcam_original_frame = None
                last_webcam_annotated_frame = None
                webcam_detection_ids: list[str] = []
                wc_frame_idx        = 0
                wc_start_time       = time.time()

                while st.session_state.run_webcam:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    h, w = frame.shape[:2]
                    if w > 1100:
                        frame = cv2.resize(frame, (1100, int(h * 1100 / w)))
                        h, w  = frame.shape[:2]

                    t0      = time.time()
                    results = predict_frame(frame, confidence)
                    fps_val = 1.0 / max(time.time() - t0, 1e-4)

                    frame_dets     = yolo_boxes_to_detections(results[0].boxes, h, w)
                    webcam_location = st.session_state.get("gps_location")
                    if webcam_location is not None and frame_dets:
                        st.session_state.risk_gps_points.append(
                            (webcam_location.latitude, webcam_location.longitude)
                        )
                    repeat_count = repeated_location_count(
                        st.session_state.risk_gps_points,
                        radius_m=25.0,
                    )
                    frame_analysis = run_analysis(
                        frame_dets,
                        repeated_location_count=repeat_count,
                    )
                    webcam_events = record_pothole_events(
                        frame_dets,
                        "Webcam",
                        st.session_state.get("gps_location"),
                        st.session_state.pothole_events,
                        road_condition=frame_analysis.condition,
                        recommended_speed_kmh=frame_analysis.speed_kmh,
                        frame_number=wc_frame_idx + 1,
                        session_id=st.session_state.active_webcam_session_id,
                        location_source=(
                            "Browser GPS"
                            if st.session_state.get("gps_location")
                            else "Unavailable"
                        ),
                    )
                    webcam_detection_ids.extend(
                        event["detection_id"] for event in webcam_events
                    )
                    fs             = frame_analysis.summary
                    wc_frame_idx  += 1
                    wc_frames_processed += 1
                    webcam_confidence_total += sum(
                        detection.confidence for detection in frame_dets
                    )
                    webcam_confidence_count += len(frame_dets)
                    last_webcam_original_frame = frame.copy()

                    wc_acc["total"]    += fs.total
                    wc_acc["minor"]    += fs.minor
                    wc_acc["moderate"] += fs.moderate
                    wc_acc["severe"]   += fs.severe
                    if fs.total > 0:
                        wc_frames_potholes += 1

                    fc = frame_analysis.condition
                    if fc == "Poor" and wc_worst_seen != "Poor":
                        wc_worst_seen = "Poor";  wc_worst_frame = wc_frame_idx
                    elif fc == "Moderate" and wc_worst_seen == "Good":
                        wc_worst_seen = "Moderate"; wc_worst_frame = wc_frame_idx
                    if webcam_result_analysis is None or wc_worst_frame == wc_frame_idx:
                        webcam_result_analysis = frame_analysis

                    st.session_state.vid_acc              = wc_acc.copy()
                    st.session_state.vid_frames_processed = wc_frames_processed
                    st.session_state.vid_frames_potholes  = wc_frames_potholes
                    st.session_state.vid_worst_seen       = wc_worst_seen
                    st.session_state.vid_worst_frame      = wc_worst_frame

                    annotated = draw_boxes(frame, frame_analysis, fps_val, confidence)
                    last_webcam_annotated_frame = annotated

                    frame_ph.image(annotated, channels="BGR", use_container_width=True)
                    perf_ph.markdown(
                        f'<div style="display:flex;gap:8px;margin-top:4px;flex-wrap:wrap;">'
                        f'<span class="fps-tag">⚡ {fps_val:.1f} FPS</span>'
                        f'<span class="fps-tag">⏱ {1/fps_val*1000:.0f} ms</span>'
                        f'<span class="fps-tag">🎯 Conf: {confidence:.2f}</span>'
                        f'</div>', unsafe_allow_html=True)

                    render_dashboard(frame_analysis, ph=dash_ph)
                    play_alert(frame_analysis.condition)

                    st.session_state.last_frame = annotated

                cap.release()

                st.session_state.vid_duration_sec    = round(time.time() - wc_start_time)
                st.session_state.vid_stopped_by_user = True
                webcam_processing_seconds = time.time() - wc_start_time
                st.session_state.studio_result = DetectionResult(
                    source_type="Webcam",
                    filename=None,
                    counts=wc_acc.copy(),
                    analysis=webcam_result_analysis,
                    confidence_average=(
                        webcam_confidence_total / webcam_confidence_count
                        if webcam_confidence_count
                        else None
                    ),
                    confidence_count=webcam_confidence_count,
                    processing_seconds=(
                        webcam_processing_seconds if wc_frames_processed else None
                    ),
                    processing_fps=(
                        wc_frames_processed / webcam_processing_seconds
                        if wc_frames_processed and webcam_processing_seconds > 0
                        else None
                    ),
                    frame_count=wc_frames_processed,
                    original_media=(
                        _encode_result_frame(last_webcam_original_frame)
                        if last_webcam_original_frame is not None
                        else None
                    ),
                    original_media_type="image",
                    annotated_image=(
                        _encode_result_frame(last_webcam_annotated_frame)
                        if last_webcam_annotated_frame is not None
                        else None
                    ),
                    annotated_filename="webcam-last-frame-annotated.png",
                    detection_ids=webcam_detection_ids,
                )
                st.session_state.studio_detection_ids = webcam_detection_ids

                finalize_session(
                    st.session_state.active_webcam_session_id,
                    frame_count=wc_frames_processed,
                    road_condition=wc_worst_seen,
                    risk_level={
                        "Good": "low",
                        "Moderate": "medium",
                        "Poor": "high",
                    }[wc_worst_seen],
                    recommended_speed_kmh={
                        "Good": 60,
                        "Moderate": 40,
                        "Poor": 20,
                    }[wc_worst_seen],
                )

                # Reset dashboard to idle on stop
                st.session_state.last_analysis = _IDLE
                render_dashboard(_IDLE, ph=dash_ph)
                st.rerun()

        # ── Show idle dashboard after webcam stopped (runs on rerun) ───────────
        if (not st.session_state.run_webcam
                and st.session_state.last_analysis is not None):
            render_dashboard(_IDLE, ph=dash_ph)

    render_results_dashboard(
        st.session_state.get("studio_result"),
        on_clear=_clear_studio_results,
    )

    if st.session_state.pothole_events:
        st.markdown("#### Session pothole events")
        event_rows = [
            {
                key: value
                for key, value in event.items()
                if key != "_monotonic" and key != "bbox"
            }
            for event in st.session_state.pothole_events
        ]
        st.dataframe(event_rows, use_container_width=True, hide_index=True)

    render_footer()


# ╔══════════════════════════════════════════════════════════════════════════════╗
#   PAGE ▸ DETECTION HISTORY
# ╚══════════════════════════════════════════════════════════════════════════════╝
elif page == "history":
    page_header(
        "Detection History",
        "Search, filter, inspect, and export saved AI detection events and session summaries.",
        eyebrow="SAVED RECORDS",
        icon="◷",
    )

    all_records = filter_detection_history(limit=10000)
    all_sessions = list_session_summaries(limit=10000)
    stats = history_statistics(all_records)

    section_header(
        "Saved detection statistics",
        "Severity totals from the currently available saved detection records.",
        eyebrow="HISTORY OVERVIEW",
    )
    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
    metric_col1.metric("Total detections", stats["total"])
    metric_col2.metric("Minor", stats["minor"])
    metric_col3.metric("Moderate", stats["moderate"])
    metric_col4.metric("Severe", stats["severe"])

    section_header(
        "Filter detection records",
        "Narrow saved records by date, severity, source, session, and GPS availability.",
        eyebrow="SEARCH & FILTER",
    )
    record_dates = []
    for record in all_records:
        try:
            record_dates.append(
                datetime.fromisoformat(
                    record["timestamp"].replace("Z", "+00:00")
                ).date()
            )
        except (KeyError, TypeError, ValueError):
            continue
    default_start = min(record_dates) if record_dates else date.today()
    default_end = max(record_dates) if record_dates else date.today()
    session_values = sorted({
        record["session_id"] for record in all_records
        if record.get("session_id")
    })

    filter_col1, filter_col2, filter_col3 = st.columns(3)
    with filter_col1:
        start_date = st.date_input(
            "Start date",
            value=default_start,
            min_value=default_start,
            max_value=default_end,
        )
        selected_severities = st.multiselect(
            "Severity",
            ["Minor", "Moderate", "Severe"],
            default=["Minor", "Moderate", "Severe"],
        )
    with filter_col2:
        end_date = st.date_input(
            "End date",
            value=default_end,
            min_value=default_start,
            max_value=default_end,
        )
        selected_sources = st.multiselect(
            "Detection source",
            ["Image", "Video", "Webcam"],
            default=["Image", "Video", "Webcam"],
        )
    with filter_col3:
        selected_session = st.selectbox(
            "Session ID",
            ["All sessions"] + session_values,
            index=0,
        )
        gps_option = st.selectbox(
            "GPS availability",
            ["All", "GPS available", "No GPS"],
            index=0,
        )

    search_id = st.text_input(
        "Search detection ID",
        placeholder="Paste a detection ID",
        help="Matches the exact saved detection identifier.",
    )
    gps_available = None
    if gps_option == "GPS available":
        gps_available = True
    elif gps_option == "No GPS":
        gps_available = False

    filtered_records = filter_detection_history(
        start_date=start_date,
        end_date=end_date,
        severities=selected_severities,
        source_types=selected_sources,
        session_id=None if selected_session == "All sessions" else selected_session,
        gps_available=gps_available,
        detection_id=search_id.strip() if search_id.strip() else None,
        limit=10000,
    )
    filtered_stats = history_statistics(filtered_records)
    st.caption(
        f"Showing {len(filtered_records)} records "
        f"({filtered_stats['minor']} Minor, "
        f"{filtered_stats['moderate']} Moderate, "
        f"{filtered_stats['severe']} Severe)"
    )

    rows = shape_history_rows(filtered_records)
    if rows:
        st.dataframe(
            rows,
            use_container_width=True,
            hide_index=True,
            column_order=[
                "detection_id", "session_id", "pothole_count", "severity",
                "confidence", "timestamp", "source_type", "latitude",
                "longitude", "gps_accuracy_m", "road_condition", "risk_level",
                "frame_number", "video_timestamp_sec",
            ],
        )
        st.download_button(
            "⬇️ Export CSV",
            data=history_to_csv(filtered_records),
            file_name="pothole_detection_history.csv",
            mime="text/csv",
        )

        section_header(
            "Detection details",
            "Inspect the saved fields for one filtered detection event.",
            eyebrow="RECORD DETAIL",
        )
        detail_options = [
            f"{record['detection_id']} | {record['severity']} | {record['timestamp']}"
            for record in filtered_records
        ]
        selected_detail = st.selectbox(
            "Select detection record",
            detail_options,
            index=0,
        )
        selected_id = selected_detail.split(" | ", 1)[0]
        detail = get_detection(selected_id)
        if detail:
            st.dataframe(
                [
                    {"Field": key.replace("_", " ").title(), "Value": value}
                    for key, value in detail.items()
                ],
                use_container_width=True,
                hide_index=True,
            )
    else:
        st.info("No detection history matches the selected filters.")
        st.download_button(
            "⬇️ Export CSV",
            data=history_to_csv([]),
            file_name="pothole_detection_history.csv",
            mime="text/csv",
            disabled=True,
        )

    section_header(
        "Session summaries",
        "Completed and in-progress image, video, and webcam processing sessions.",
        eyebrow="PROCESSING SESSIONS",
    )
    if all_sessions:
        st.dataframe(
            all_sessions,
            use_container_width=True,
            hide_index=True,
            column_order=[
                "session_id", "source_type", "original_filename", "started_at",
                "completed_at", "status", "frame_count", "detection_count",
                "minor_count", "moderate_count", "severe_count",
                "road_condition", "risk_level", "recommended_speed_kmh",
            ],
        )
    else:
        st.info("No session summaries are currently saved.")
    render_footer()


# ╔══════════════════════════════════════════════════════════════════════════════╗
#   PAGE ▸ GPS POTHOLE MAP
# ╚══════════════════════════════════════════════════════════════════════════════╝
elif page == "map":
    page_header(
        "Pothole Map",
        "Explore saved AI detections with validated GPS coordinates. Only recorded locations are shown.",
        eyebrow="GPS INSIGHTS",
        icon="◎",
    )

    gps_records = list_gps_detections()
    current_location = st.session_state.get("gps_location")

    current_location_legend = (
        '<span><i class="pp-map-legend-dot pp-map-location"></i>Current location</span>'
        if current_location is not None
        else ""
    )
    st.markdown(
        '<div class="pp-map-legend">'
        '<span><i class="pp-map-legend-dot pp-map-minor"></i>Minor</span>'
        '<span><i class="pp-map-legend-dot pp-map-moderate"></i>Moderate</span>'
        '<span><i class="pp-map-legend-dot pp-map-severe"></i>Severe</span>'
        f'{current_location_legend}</div>',
        unsafe_allow_html=True,
    )

    if not gps_records:
        st.info(
            "No GPS-tagged potholes have been saved yet. Run webcam detection "
            "with valid GPS access to create map records."
        )
        if current_location is not None:
            st.markdown("#### Current user location")
            st.write(
                f"{current_location.latitude:.6f}, {current_location.longitude:.6f} "
                f"(accuracy ±{current_location.accuracy_m:.1f} m)"
            )
            render_map(build_map([], current_location))
        render_footer()
    else:
        record_dates = [record_date(record) for record in gps_records]
        record_dates = [item for item in record_dates if item is not None]
        if record_dates:
            min_record_date = min(record_dates)
            max_record_date = max(record_dates)
        else:
            min_record_date = max_record_date = date.today()

        section_header(
            "Map display",
            "Choose marker clustering and density visualization for saved GPS detections.",
            eyebrow="MAP CONTROLS",
        )
        refresh_col, cluster_col, density_col = st.columns([1, 1, 1])
        with refresh_col:
            if st.button("🔄 Refresh map data"):
                st.rerun()
        with cluster_col:
            clustered_map = st.checkbox("Cluster nearby markers", value=True)
        with density_col:
            show_density = st.checkbox("Show pothole density", value=True)

        section_header(
            "Filter mapped detections",
            "The map and metrics reflect only records that match these filters.",
            eyebrow="MAP FILTERS",
        )
        filter_col1, filter_col2, filter_col3, filter_col4 = st.columns([1.5, 1, 1, 1])
        with filter_col1:
            selected_severities = st.multiselect(
                "Severity",
                list(SEVERITIES),
                default=list(SEVERITIES),
            )
        with filter_col2:
            start_date = st.date_input(
                "From date",
                value=min_record_date,
                min_value=min_record_date,
                max_value=max_record_date,
            )
        with filter_col3:
            end_date = st.date_input(
                "To date",
                value=max_record_date,
                min_value=min_record_date,
                max_value=max_record_date,
            )
        with filter_col4:
            maximum_accuracy = st.number_input(
                "Maximum GPS accuracy (m)",
                min_value=1.0,
                max_value=10000.0,
                value=50.0,
                step=1.0,
                help="Exclude markers whose saved GPS accuracy exceeds this value.",
            )

        if start_date is None or end_date is None:
            st.error("Select both a start date and an end date.")
            filtered_records = []
        elif start_date > end_date:
            st.error("The start date must be on or before the end date.")
            filtered_records = []
        else:
            filtered_records = filter_detections(
                gps_records,
                selected_severities,
                start_date,
                end_date,
                float(maximum_accuracy),
            )

        stats = severity_statistics(filtered_records)
        risk_stats = road_risk_statistics(filtered_records)
        section_header(
            "Filtered map statistics",
            "Counts below are based on saved GPS detections and the current map filters.",
            eyebrow="SAVED GPS DATA",
        )
        (metric_col1, metric_col2, metric_col3,
         metric_col4, metric_col5) = st.columns(5)
        metric_col1.metric("Total GPS-tagged", len(gps_records))
        metric_col2.metric("Shown by filters", len(filtered_records))
        for column, severity in zip((metric_col3, metric_col4, metric_col5), SEVERITIES):
            column.metric(f"{severity} potholes", stats[severity])

        risk_col1, risk_col2, risk_col3 = st.columns(3)
        risk_col1.metric("Low road risk", risk_stats["low"])
        risk_col2.metric("Medium road risk", risk_stats["medium"])
        risk_col3.metric("High road risk", risk_stats["high"])

        if current_location is not None:
            st.caption(
                f"Current user location: {current_location.latitude:.6f}, "
                f"{current_location.longitude:.6f} "
                f"(accuracy ±{current_location.accuracy_m:.1f} m)."
            )
        else:
            st.caption("Current user location is unavailable in this browser session.")

        if not filtered_records:
            st.info("No saved GPS potholes match the selected severity and date filters.")
        else:
            render_map(build_map(
                filtered_records,
                current_location,
                clustered=clustered_map,
                show_heatmap=show_density,
            ))
        render_footer()


# ╔══════════════════════════════════════════════════════════════════════════════╗
#   PAGE ▸ SAFE ROUTES
# ╚══════════════════════════════════════════════════════════════════════════════╝
elif page == "routes":
    page_header(
        "Safe Route Recommendation",
        "Compare actual OpenStreetMap routes against saved GPS-tagged pothole records.",
        eyebrow="ROUTE PLANNING",
        icon="⌁",
    )

    section_header(
        "Plan a safer route",
        "Enter two locations. Route options are retrieved from the existing routing service.",
        eyebrow="ROUTE INPUT",
    )
    source_text = st.text_input("Source", placeholder="e.g. Ahmedabad, Gujarat")
    destination_text = st.text_input("Destination", placeholder="e.g. Gandhinagar, Gujarat")
    corridor_m = st.slider(
        "Pothole corridor radius (meters)",
        min_value=25,
        max_value=500,
        value=150,
        step=25,
        help="A recorded pothole is associated with a route if it falls within this distance.",
    )

    route_options = st.session_state.get("safe_route_options", [])
    if st.button("🔎 Find alternative routes"):
        if not source_text.strip() or not destination_text.strip():
            st.error("Enter both source and destination.")
        else:
            try:
                source_location = geocode_place(source_text)
                destination_location = geocode_place(destination_text)
                raw_routes = get_alternative_routes(source_location, destination_location)
                potholes = list_gps_detections(limit=10000)
                route_options = build_route_comparison(raw_routes, potholes, float(corridor_m))
                st.session_state.safe_route_options = route_options
                st.session_state.safe_route_source = source_location
                st.session_state.safe_route_destination = destination_location
                st.session_state.safe_route_potholes = potholes
            except (ValueError, TimeoutError, OSError) as exc:
                st.error(f"Could not calculate routes: {exc}")
                route_options = []

    source_location = st.session_state.get("safe_route_source")
    destination_location = st.session_state.get("safe_route_destination")

    if route_options:
        safest = recommend_safest_route(route_options)
        st.info(
            "Safety comparison uses 75% recorded pothole risk and 25% relative distance. "
            "Recorded potholes do not prove that every surveyed road section is safe; "
            "unsurveyed sections are not marked as safe."
        )

        section_header(
            "Route comparison",
            "Risk reflects saved pothole evidence along each returned route, not a guarantee of road safety.",
            eyebrow="AVAILABLE ROUTES",
        )
        comparison_rows = []
        for index, route in enumerate(route_options, start=1):
            comparison_rows.append({
                "Route": route.name,
                "Distance km": round(route.distance_m / 1000.0, 2),
                "Duration min": round(route.duration_s / 60.0, 1),
                "Risk score": route.risk_score,
                "Risk level": route.risk_level,
                "Recorded potholes": len(route.potholes),
                "Recommended": "Yes" if safest is route else "No",
            })
        st.dataframe(comparison_rows, use_container_width=True, hide_index=True)

        if safest:
            st.success(
                f"Recommended: {safest.name} — "
                f"{safest.risk_level} recorded risk ({safest.risk_score:.1f}/100), "
                f"{safest.distance_m / 1000.0:.2f} km."
            )
            st.warning(safest.warning)

        center = (
            (source_location.latitude + destination_location.latitude) / 2,
            (source_location.longitude + destination_location.longitude) / 2,
        )
        route_map = folium.Map(location=center, zoom_start=12, tiles="OpenStreetMap")

        recommended_id = route_options.index(safest) if safest in route_options else -1
        route_colors = ["#22c55e", "#f59e0b", "#ef4444", "#8b5cf6", "#38bdf8"]
        for index, route in enumerate(route_options):
            color = route_colors[index % len(route_colors)]
            folium.PolyLine(
                [(lat, lon) for lat, lon in route.geometry],
                color=color,
                weight=7 if index == recommended_id else 4,
                opacity=0.95 if index == recommended_id else 0.65,
                tooltip=(
                    f"{route.name}: {route.risk_level} risk "
                    f"({route.risk_score:.1f}/100), "
                    f"{route.distance_m / 1000.0:.2f} km"
                ),
            ).add_to(route_map)

            for pothole in route.potholes:
                severity = pothole.get("severity")
                marker_color = {
                    "Minor": "green",
                    "Moderate": "orange",
                    "Severe": "red",
                }.get(severity, "gray")
                folium.CircleMarker(
                    location=(pothole["latitude"], pothole["longitude"]),
                    radius=6,
                    color=marker_color,
                    fill=True,
                    fill_opacity=0.85,
                    popup=folium.Popup(
                        (
                            f"<b>Detection ID:</b> {pothole.get('detection_id')}<br>"
                            f"<b>Severity:</b> {severity}<br>"
                            f"<b>Confidence:</b> {float(pothole.get('confidence', 0)):.1%}<br>"
                            f"<b>Route distance:</b> "
                            f"{pothole.get('distance_from_route_m', 0):.1f} m"
                        ),
                        max_width=300,
                    ),
                    tooltip=f"{severity} recorded pothole",
                ).add_to(route_map)

        folium.Marker(
            (source_location.latitude, source_location.longitude),
            tooltip="Source",
            icon=folium.Icon(color="green", icon="play", prefix="glyphicon"),
        ).add_to(route_map)
        folium.Marker(
            (destination_location.latitude, destination_location.longitude),
            tooltip="Destination",
            icon=folium.Icon(color="blue", icon="flag", prefix="glyphicon"),
        ).add_to(route_map)
        st_folium(route_map, use_container_width=True, returned_objects=[])

        section_header(
            "High-risk road sections",
            "Recorded high-risk routes are listed below; roads without detections remain unsurveyed.",
            eyebrow="SAFETY NOTES",
        )
        high_risk_routes = [route for route in route_options if route.risk_level == "High"]
        if high_risk_routes:
            for route in high_risk_routes:
                severe_count = sum(
                    pothole.get("severity") == "Severe"
                    for pothole in route.potholes
                )
                st.error(
                    f"{route.name}: {len(route.potholes)} recorded potholes near the route "
                    f"including {severe_count} Severe detections."
                )
        else:
            st.success(
                "No generated route is currently classified High Risk from the recorded database."
            )
        st.caption(
            "This recommendation is evidence from GPS-tagged detections only. "
            "Road sections without saved potholes are unsurveyed, not verified safe."
        )
    else:
        st.info(
            "Enter a source and destination to retrieve actual OpenStreetMap routes "
            "and compare them against saved pothole records."
        )

    render_footer()


# ╔══════════════════════════════════════════════════════════════════════════════╗
#   PAGE ▸ PUBLIC REPORTING & ANALYTICS
# ╚══════════════════════════════════════════════════════════════════════════════╝
elif page == "reports":
    page_header(
        "Analytics & Community Reports",
        "Review saved AI detection activity and manage community submissions as distinct data sources.",
        eyebrow="ROAD INSIGHTS",
        icon="▤",
    )

    detection_records = filter_detection_history(limit=10000)
    detection_stats = history_statistics(detection_records)
    section_header(
        "Saved AI detection analytics",
        "Detection totals come from saved model events and are separate from community reports.",
        eyebrow="AI DETECTION DATA",
    )
    source_totals = {
        source: sum(record.get("source_type") == source for record in detection_records)
        for source in ("Image", "Video", "Webcam")
    }
    detection_metric_columns = st.columns(4)
    detection_metric_columns[0].metric("Saved detections", detection_stats["total"])
    detection_metric_columns[1].metric("Image events", source_totals["Image"])
    detection_metric_columns[2].metric("Video events", source_totals["Video"])
    detection_metric_columns[3].metric("Webcam events", source_totals["Webcam"])
    detection_severity_rows = [
        {"Severity": severity, "Saved detections": detection_stats[severity.lower()]}
        for severity in ("Minor", "Moderate", "Severe")
    ]
    if detection_records:
        st.bar_chart(detection_severity_rows, x="Severity", y="Saved detections")
    else:
        st.info("No saved AI detections are available for analytics yet.")
    st.caption(
        "AI analytics use up to the latest 10,000 saved detection records. "
        "Unsaved session activity is not included."
    )

    section_header(
        "Community report submission",
        "Public submissions are user-assessed, not AI-confirmed.",
        eyebrow="REPORT A ROAD HAZARD",
    )
    st.warning(
        "A community report is not an AI detection. Pending and verified reports "
        "remain separately identified throughout history, analytics, and mapping."
    )
    section_header(
        "Submit a pothole report",
        "Share a reporter-assessed road hazard. Location and image are optional.",
        eyebrow="NEW REPORT",
    )
    report_severity = st.selectbox(
        "Your estimated pothole severity",
        ["Minor", "Moderate", "Severe"],
        key="report_severity",
    )
    report_description = st.text_area(
        "Description",
        max_chars=2000,
        placeholder="Describe the location, road direction, and visible hazard.",
        key="report_description",
    )
    report_location_option = st.radio(
        "Location association",
        ["No location", "Browser GPS", "Manual coordinates"],
        horizontal=True,
        key="report_location_option",
    )
    report_location = None
    manual_latitude = None
    manual_longitude = None
    manual_accuracy = None
    if report_location_option == "Browser GPS":
        report_location = render_gps_capture()
        if report_location is None:
            st.caption("No browser location is attached unless a valid GPS fix is available.")
    elif report_location_option == "Manual coordinates":
        manual_col1, manual_col2, manual_col3 = st.columns(3)
        with manual_col1:
            manual_latitude = st.text_input("Latitude", key="report_manual_latitude")
        with manual_col2:
            manual_longitude = st.text_input("Longitude", key="report_manual_longitude")
        with manual_col3:
            manual_accuracy = st.text_input(
                "GPS accuracy in meters (optional)",
                key="report_manual_accuracy",
            )
        st.caption("Manual coordinates are user-provided; accuracy can be left blank if unknown.")
    report_image = st.file_uploader(
        "Pothole image (optional, maximum 10 MB)",
        type=["jpg", "jpeg", "png", "webp"],
        key="report_image",
    )

    if st.button("Submit public report", key="submit_public_report"):
        try:
            source = "Unavailable"
            latitude = longitude = accuracy = timestamp_ms = None
            image_bytes = report_image.getvalue() if report_image else None
            if report_location_option == "Browser GPS":
                if report_location is None:
                    raise ValueError("A valid browser GPS fix is not available.")
                source = "Browser GPS"
                latitude = report_location.latitude
                longitude = report_location.longitude
                accuracy = report_location.accuracy_m
                timestamp_ms = datetime.fromisoformat(
                    report_location.timestamp.replace("Z", "+00:00")
                ).timestamp() * 1000.0
            elif report_location_option == "Manual coordinates":
                if not manual_latitude.strip() or not manual_longitude.strip():
                    raise ValueError("Enter both latitude and longitude.")
                source = "Manual"
                latitude = float(manual_latitude)
                longitude = float(manual_longitude)
                accuracy = float(manual_accuracy) if manual_accuracy.strip() else None
                timestamp_ms = datetime.now().timestamp() * 1000.0

            current_reporter = get_current_user() or {}
            saved_report, duplicate_matches = submit_report(
                severity=report_severity,
                description=report_description,
                location_source=source,
                latitude=latitude,
                longitude=longitude,
                gps_accuracy_m=accuracy,
                gps_timestamp_ms=timestamp_ms,
                image_bytes=image_bytes,
                user_id=current_reporter.get("id"),
                address_details=(
                    report_location.address
                    if report_location_option == "Browser GPS" and report_location
                    else None
                ),
            )
            st.success(f"Report submitted as Pending. Report ID: {saved_report['report_id']}")
            if saved_report.get("is_duplicate"):
                st.info(
                    "Linked as a supporting submission to canonical report "
                    f"{saved_report['canonical_report_id']}. Your original report "
                    "and image remain individually traceable."
                )
            elif duplicate_matches:
                st.warning(
                    f"{len(duplicate_matches)} report(s) are within the configured "
                    f"{duplicate_radius_m():g} m duplicate-review radius. "
                    "This report remains independent because it is not a duplicate of an earlier report."
                )
                st.dataframe(duplicate_matches, use_container_width=True, hide_index=True)
        except (ValueError, OSError, SQLAlchemyError) as exc:
            st.error(f"Report was not submitted: {exc}")

    reports = list_reports()
    review_success_message = st.session_state.pop("report_review_success", None)
    if review_success_message:
        st.success(review_success_message)
    report_stats = report_statistics(reports)
    section_header(
        "Community report totals",
        "These counts represent public submissions and their review status, not AI detections.",
        eyebrow="CURRENT REPORT DATA",
    )
    stats_col1, stats_col2, stats_col3, stats_col4 = st.columns(4)
    stats_col1.metric("Total public reports", report_stats["total"])
    stats_col2.metric("Pending", report_stats["pending"])
    stats_col3.metric("Verified", report_stats["verified"])
    stats_col4.metric("Resolved", report_stats["resolved"])

    section_header(
        "Report history",
        "Filter and inspect user-submitted reports and their review status.",
        eyebrow="COMMUNITY RECORDS",
    )
    selected_report_status = st.selectbox(
        "Filter report status",
        ["All"] + list(REPORT_STATUSES),
        key="report_status_filter",
    )
    search_report_id = st.text_input("Search Report ID", key="report_id_search").strip()
    visible_reports = [
        report for report in reports
        if (selected_report_status == "All" or report["status"] == selected_report_status)
        and (not search_report_id or search_report_id.lower() in report["report_id"].lower())
    ]
    history_rows = [
        {
            "report_id": report["report_id"],
            "submitted_at": report["submitted_at"],
            "status": report["status"],
            "severity (reporter-assessed)": report["severity"],
            "description": report["description"],
            "latitude": report["latitude"],
            "longitude": report["longitude"],
            "gps_accuracy_m": report["gps_accuracy_m"],
            "location_source": report["location_source"],
            "has_image": bool(report["image_reference"]),
            "canonical_report_id": report.get("canonical_report_id"),
            "linked_reports": report.get("linked_report_count", 0),
        }
        for report in visible_reports
    ]
    st.dataframe(history_rows, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Export report history CSV",
        data=report_csv(visible_reports),
        file_name="pothole_public_reports.csv",
        mime="text/csv",
        disabled=not visible_reports,
    )

    if visible_reports:
        selected_report_option = st.selectbox(
            "View report details",
            [
                f"{report['report_id']} | {report['status']} | {report['severity']}"
                for report in visible_reports
            ],
            key="report_details_select",
        )
        selected_report_id = selected_report_option.split(" | ", 1)[0]
        selected_report = get_report(selected_report_id)
        if selected_report:
            st.json(selected_report)
            if selected_report.get("is_duplicate"):
                st.info(
                    "This is a supporting submission linked to canonical report "
                    f"{selected_report.get('canonical_report_id')}."
                )
            else:
                linked_count = selected_report.get("linked_report_count", 0)
                st.caption(
                    f"Reported by {linked_count + 1} citizen(s); {linked_count} linked duplicate(s)."
                )
            image_path = report_image_path(selected_report.get("image_reference"))
            if image_path:
                st.image(str(image_path), caption="User-submitted report image")
            elif selected_report.get("image_reference"):
                st.warning("The report image file is unavailable.")

    section_header(
        "Reported severity",
        "Counts are based on community-selected severity, not model classifications.",
        eyebrow="REPORT ANALYTICS",
    )
    severity_rows = [
        {
            "severity (reporter-assessed)": severity,
            "reports": report_stats["severity"][severity],
        }
        for severity in ("Minor", "Moderate", "Severe")
    ]
    st.bar_chart(severity_rows, x="severity (reporter-assessed)", y="reports")

    priority_rows = report_risk_rows(reports)
    section_header(
        "Verified-report road-priority map",
        "Map and priority indicator use only GPS-tagged Verified or Resolved reports.",
        eyebrow="REVIEWED LOCATION INSIGHTS",
    )
    st.caption(
        "This heatmap uses only GPS-tagged Verified/Resolved public reports. "
        "Priority score is a transparent report-density/severity indicator, not an "
        "AI-confirmed road-risk measurement."
    )
    report_map = build_report_heatmap(reports)
    if report_map is not None:
        st_folium(report_map, use_container_width=True, returned_objects=[])
        st.dataframe(priority_rows, use_container_width=True, hide_index=True)
        high_priority = [row for row in priority_rows if row["risk_level"] == "High"]
        st.metric("High-priority report locations", len(high_priority))
    else:
        st.info("No GPS-tagged Verified or Resolved reports are available for the report heatmap.")

    section_header(
        "Authorized report review",
        "Status changes are available only when server-side reviewer access is configured.",
        eyebrow="ADMINISTRATION",
    )
    reviewer_secret = os.getenv("POTHOLE_REPORT_REVIEW_PASSWORD", "")
    if not reviewer_secret:
        st.warning(
            "Review actions are disabled. Configure POTHOLE_REPORT_REVIEW_PASSWORD "
            "on the server before enabling status changes."
        )
    else:
        supplied_secret = st.text_input(
            "Reviewer access password",
            type="password",
            key="report_review_password",
        )
        review_authorized = bool(
            supplied_secret
            and hmac.compare_digest(supplied_secret, reviewer_secret)
        )
        if not review_authorized:
            st.info("Enter the configured reviewer password to access review actions.")
        else:
            reviewable_reports = [
                report for report in reports
                if report["status"] in ("Pending", "Verified")
                and not report.get("is_duplicate", False)
            ]
            if not reviewable_reports:
                st.info("There are no canonical reports awaiting review or resolution.")
            else:
                review_options = {
                    f"{report['report_id']} | {report['status']} | {report['severity']}":
                    report
                    for report in reviewable_reports
                }
                chosen_report_label = st.selectbox(
                    "Select report for review",
                    list(review_options),
                    key="report_review_select",
                )
                chosen_report = review_options[chosen_report_label]
                reviewer_name = os.getenv(
                    "POTHOLE_REPORT_REVIEWER", "authorized-reviewer"
                )
                reviewer_user_id = (get_current_user() or {}).get("id")
                evidence = get_report_evidence(chosen_report["report_id"])
                if evidence:
                    st.caption(
                        "Duplicate report section — all citizen submissions remain "
                        "individually traceable; no images were combined or deleted."
                    )
                    evidence_col1, evidence_col2 = st.columns(2)
                    evidence_col1.metric(
                        "Citizen submissions", evidence["submission_count"]
                    )
                    evidence_col2.metric(
                        "Linked duplicates", evidence["linked_report_count"]
                    )
                    st.caption(
                        f"Reported by {evidence['submission_count']} citizen(s)."
                    )
                    submission_rows = [
                        {
                            "report_id": item["report_id"],
                            "role": "Canonical" if item["is_canonical"] else "Supporting",
                            "submitted_at": item["submitted_at"],
                            "status": item["status"],
                            "severity (reporter-assessed)": item["severity"],
                            "latitude": item["latitude"],
                            "longitude": item["longitude"],
                            "gps_accuracy_m": item["gps_accuracy_m"],
                            "image_available": item["image_available"],
                        }
                        for item in evidence["submissions"]
                    ]
                    st.dataframe(submission_rows, use_container_width=True, hide_index=True)
                    for item in evidence["submissions"]:
                        image_path = report_image_path(item["image_reference"])
                        if image_path:
                            st.image(
                                str(image_path),
                                caption=f"{item['report_id']} | {item['submitted_at']}",
                            )
                        elif item["image_reference"]:
                            st.caption(
                                f"Image unavailable for submission {item['report_id']}."
                            )
                    if evidence["linked_complaint"]:
                        st.caption("Linked complaint (status is not changed by merging).")
                        st.json(evidence["linked_complaint"])
                    else:
                        st.caption("No complaint is linked to this canonical report.")
                    if evidence["candidates"]:
                        candidate_options = {
                            f"{item['report_id']} | {item['status']} | {item['severity']}":
                            item["report_id"]
                            for item in evidence["candidates"]
                        }
                        selected_candidate = st.selectbox(
                            "Link an unlinked nearby report as a duplicate",
                            list(candidate_options),
                            key="report_duplicate_candidate_select",
                        )
                        if st.button(
                            "Link candidate report as duplicate",
                            key="link_duplicate_report",
                        ):
                            try:
                                linked = merge_report_as_duplicate(
                                    candidate_options[selected_candidate],
                                    chosen_report["report_id"],
                                    reviewer_name,
                                    supplied_secret,
                                    actor_user_id=reviewer_user_id,
                                )
                                st.session_state["report_review_success"] = (
                                    f"Report {linked['report_id']} linked to canonical "
                                    f"report {chosen_report['report_id']}."
                                )
                                st.rerun()
                            except (
                                ReportMergeError,
                                ReportNotFoundError,
                                ReportAuthorizationError,
                                ValueError,
                            ) as exc:
                                st.error(f"Report duplicate was not linked: {exc}")
                target_status = (
                    "Verified" if chosen_report["status"] == "Pending" else "Resolved"
                )
                status_col, reject_col = st.columns(2)
                with status_col:
                    if st.button(
                        f"Mark report {target_status}",
                        key="update_public_report_status",
                    ):
                        try:
                            updated_report = review_report_status(
                                chosen_report["report_id"],
                                target_status,
                                reviewer_name,
                                supplied_secret,
                            )
                            st.session_state["report_review_success"] = (
                                f"Report status changed to {updated_report['status']}."
                            )
                            st.rerun()
                        except (
                            ReportNotFoundError,
                            ReportTransitionError,
                            ReportAuthorizationError,
                            ValueError,
                        ) as exc:
                            st.error(f"Report status was not changed: {exc}")
                with reject_col:
                    if st.button("Reject report", key="reject_public_report"):
                        try:
                            rejected = reject_report(
                                chosen_report["report_id"],
                                reviewer_name,
                                supplied_secret,
                            )
                            st.session_state["report_review_success"] = (
                                f"Report and linked submissions rejected "
                                f"({rejected['status']})."
                            )
                            st.rerun()
                        except (
                            ReportNotFoundError,
                            ReportTransitionError,
                            ReportAuthorizationError,
                            ValueError,
                        ) as exc:
                            st.error(f"Report was not rejected: {exc}")
        st.caption(
            "The shared password is a basic deployment gate, not individual identity "
            "management. Use a proper authentication/authorization provider for public deployments."
        )

    render_footer()


# ╔══════════════════════════════════════════════════════════════════════════════╗
#   PAGE ▸ ABOUT
# ╚══════════════════════════════════════════════════════════════════════════════╝
elif page == "about":
    page_header(
        "About RoadGuard AI",
        "An AI-assisted road safety application that turns road imagery into pothole detections and practical road-condition insights.",
        eyebrow="PROJECT OVERVIEW",
        icon="ⓘ",
    )

    problem_col, objective_col = st.columns(2, gap="large")
    with problem_col:
        info_card(
            "The problem",
            "Potholes can be difficult to spot early and may cause unsafe driving conditions, vehicle damage, and delayed road maintenance. Reports can also lack consistent location and condition details.",
        )
    with objective_col:
        info_card(
            "The objective",
            "Help users inspect road images, uploaded footage, and a host-connected webcam stream; summarize detected potholes with existing severity, road-condition, speed, and warning outputs.",
        )

    section_header(
        "How the application works",
        "The interface presents results from the existing detector and analysis modules.",
        eyebrow="METHODOLOGY",
    )
    st.markdown("""
    <div class="pp-workflow">
      <div class="pp-workflow-step"><span>01</span><b>Provide road input</b><small>Image, uploaded video, or host webcam</small></div>
      <i aria-hidden="true">→</i>
      <div class="pp-workflow-step"><span>02</span><b>Detect potholes</b><small>Existing YOLO model and bounding boxes</small></div>
      <i aria-hidden="true">→</i>
      <div class="pp-workflow-step"><span>03</span><b>Analyze results</b><small>Existing severity and road-condition outputs</small></div>
      <i aria-hidden="true">→</i>
      <div class="pp-workflow-step"><span>04</span><b>Review evidence</b><small>History, GPS map, routes, and reports</small></div>
    </div>
    """, unsafe_allow_html=True)
    st.caption(
        "Community-submitted reports are user-provided evidence and are kept separate from AI detections."
    )

    section_header(
        "Project capabilities",
        "The application combines detection workflows with saved records and location-aware views.",
        eyebrow="IMPLEMENTED",
    )
    capability_columns = st.columns(3, gap="medium")
    with capability_columns[0]:
        info_card(
            "Detection workspace",
            "Image, video, and host-webcam analysis with annotated outputs and result summaries.",
        )
        info_card(
            "Detection history",
            "Filter, inspect, and export saved detection events and processing sessions.",
        )
    with capability_columns[1]:
        info_card(
            "GPS map and routes",
            "Explore records with saved GPS coordinates and compare retrieved routes against that evidence.",
        )
        info_card(
            "Community reports",
            "Submit, review, and view reporter-assessed road reports separately from model output.",
        )
    with capability_columns[2]:
        info_card(
            "Road safety insights",
            "Display the existing severity classification, road condition, recommended speed, and warnings.",
        )
        info_card(
            "Analytics",
            "Review saved detection counts and community-report distributions as separate data sources.",
        )

    section_header(
        "Technology stack",
        "Libraries and services used by the current application.",
        eyebrow="BUILT WITH",
    )
    st.markdown("""
    <div class="pp-tech-stack">
      <span class="tech-pill">Python</span>
      <span class="tech-pill">Streamlit</span>
      <span class="tech-pill">Ultralytics YOLO</span>
      <span class="tech-pill">OpenCV</span>
      <span class="tech-pill">PyTorch</span>
      <span class="tech-pill">NumPy</span>
      <span class="tech-pill">SQLAlchemy</span>
      <span class="tech-pill">SQLite</span>
      <span class="tech-pill">Folium</span>
      <span class="tech-pill">OpenStreetMap</span>
    </div>
    """, unsafe_allow_html=True)

    section_header(
        "Possible next steps",
        "These are ideas only; they are not current application features.",
        eyebrow="NOT IMPLEMENTED",
    )
    info_card(
        "Further deployment and validation",
        "Explore a dedicated mobile interface, edge-device deployment, and broader validation under varied lighting and weather conditions.",
    )
    render_footer()