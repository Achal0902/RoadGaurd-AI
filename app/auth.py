import base64
import hashlib
import hmac
import os
import re
import secrets
import time
from datetime import datetime

import bcrypt
import streamlit as st
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from database.connection import database_session, initialize_database
from database.models import User

ROLE_USER = "USER"
ROLE_ADMIN = "ADMIN"

EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
MOBILE_RE = re.compile(r"^\+?\d{7,15}$")
MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_BYTES = 72
SESSION_MAX_AGE_SECONDS = 8 * 60 * 60

_AUTH_KEYS = ("user", "auth_token")
_USER_STATE_KEYS = (
    "gps_location",
    "studio_result",
    "pothole_events",
    "last_frame",
    "last_analysis",
    "active_image_session_id",
    "active_video_session_id",
    "active_webcam_session_id",
)
_FALLBACK_SECRET = secrets.token_urlsafe(32)
_DUMMY_HASH = bcrypt.hashpw(
    secrets.token_urlsafe(16).encode("utf-8"), bcrypt.gensalt()
).decode("utf-8")


class AuthenticationError(ValueError):
    pass


class AdminBootstrapError(RuntimeError):
    pass


def normalize_email(value: str) -> str:
    return (value or "").strip().lower()


def normalize_mobile(value: str) -> str:
    raw = (value or "").strip()
    prefix = "+" if raw.startswith("+") else ""
    return prefix + re.sub(r"\D", "", raw)


def validate_name(value: str, label: str = "Full name") -> str:
    cleaned = (value or "").strip()
    if not cleaned:
        raise AuthenticationError(f"{label} is required.")
    if len(cleaned) > 255:
        raise AuthenticationError(f"{label} is too long.")
    return cleaned


def validate_email(value: str) -> str:
    email = normalize_email(value)
    if not email:
        raise AuthenticationError("Email address is required.")
    if not EMAIL_RE.fullmatch(email):
        raise AuthenticationError("Enter a valid email address.")
    return email


def validate_mobile(value: str) -> str:
    mobile = normalize_mobile(value)
    if not mobile:
        raise AuthenticationError("Mobile number is required.")
    if not MOBILE_RE.fullmatch(mobile):
        raise AuthenticationError(
            "Enter a valid mobile number with 7 to 15 digits."
        )
    return mobile


def validate_password(value: str, confirm: str | None = None) -> str:
    if not value:
        raise AuthenticationError("Password is required.")
    if len(value) < MIN_PASSWORD_LENGTH:
        raise AuthenticationError(
            f"Password must be at least {MIN_PASSWORD_LENGTH} characters long."
        )
    if len(value.encode("utf-8")) > MAX_PASSWORD_BYTES:
        raise AuthenticationError("Password is too long.")
    if confirm is not None and value != confirm:
        raise AuthenticationError("Passwords do not match.")
    return value


def hash_password(plain: str) -> str:
    raw = plain.encode("utf-8")
    if len(raw) > MAX_PASSWORD_BYTES:
        raise AuthenticationError("Password is too long.")
    return bcrypt.hashpw(raw, bcrypt.gensalt()).decode("utf-8")


def verify_password(plain: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(plain.encode("utf-8"), hashed.encode("utf-8"))
    except (ValueError, TypeError):
        return False


def _find_by_email(session, email: str):
    return session.execute(
        select(User).where(func.lower(User.email) == normalize_email(email))
    ).scalar_one_or_none()


def register_user(
    full_name: str,
    email: str,
    mobile: str,
    password: str,
    address: str | None = None,
    *,
    role: str = ROLE_USER,
    actor=None,
) -> User:
    name = validate_name(full_name)
    normalized_email = validate_email(email)
    normalized_mobile = validate_mobile(mobile)
    validated_password = validate_password(password)
    cleaned_address = (address or "").strip() or None

    if role not in (ROLE_USER, ROLE_ADMIN):
        raise AuthenticationError("Invalid role.")
    if role == ROLE_ADMIN:
        actor_role = (
            actor.get("role") if isinstance(actor, dict) else getattr(actor, "role", None)
        )
        if actor_role != ROLE_ADMIN:
            raise PermissionError("Only administrators can create admin accounts.")

    initialize_database()
    with database_session() as session:
        if _find_by_email(session, normalized_email):
            raise AuthenticationError("A user with this email already exists.")
        user = User(
            full_name=name,
            email=normalized_email,
            mobile=normalized_mobile,
            password_hash=hash_password(validated_password),
            address=cleaned_address,
            role=role,
            is_active=True,
            created_at=datetime.utcnow(),
        )
        session.add(user)
        try:
            session.flush()
            session.refresh(user)
        except IntegrityError as exc:
            raise AuthenticationError(
                "A user with this email already exists."
            ) from exc
        return user


def create_admin_user(actor, full_name: str, email: str, mobile: str, password: str, address: str | None = None) -> User:
    return register_user(
        full_name,
        email,
        mobile,
        password,
        address,
        role=ROLE_ADMIN,
        actor=actor,
    )


def login_user(email: str, password: str, *, expected_role: str | None = None) -> User:
    normalized_email = validate_email(email)
    if not password:
        raise AuthenticationError("Password is required.")

    initialize_database()
    with database_session() as session:
        user = _find_by_email(session, normalized_email)
        stored_hash = user.password_hash if user is not None else _DUMMY_HASH
        valid = verify_password(password, stored_hash)
        if user is None or not valid:
            raise AuthenticationError("Invalid email or password.")
        if not user.is_active:
            raise AuthenticationError("This account is disabled.")
        if expected_role is not None and user.role != expected_role:
            raise AuthenticationError("Invalid email or password.")
        return user


def list_users() -> list[User]:
    initialize_database()
    with database_session() as session:
        return list(session.execute(select(User).order_by(User.id)).scalars())


def ensure_admin() -> None:
    admin_email = os.getenv("ADMIN_EMAIL")
    admin_password = os.getenv("ADMIN_PASSWORD")
    if not (admin_email and admin_password):
        return

    try:
        email = validate_email(admin_email)
        validate_password(admin_password)
        name = validate_name(os.getenv("ADMIN_NAME", "Admin"), "Admin name")
        mobile = validate_mobile(os.getenv("ADMIN_MOBILE", "0000000000"))
    except AuthenticationError as exc:
        raise AdminBootstrapError(
            f"Invalid admin bootstrap configuration: {exc}"
        ) from exc

    initialize_database()
    with database_session() as session:
        existing_admin = session.execute(
            select(User.id).where(User.role == ROLE_ADMIN)
        ).first()
        if existing_admin is not None:
            return
        existing_email = _find_by_email(session, email)
        if existing_email is not None:
            if existing_email.role == ROLE_ADMIN:
                return
            raise AdminBootstrapError(
                "ADMIN_EMAIL is already registered as a non-admin user."
            )
        session.add(
            User(
                full_name=name,
                email=email,
                mobile=mobile,
                password_hash=hash_password(admin_password),
                address=None,
                role=ROLE_ADMIN,
                is_active=True,
                created_at=datetime.utcnow(),
            )
        )
        session.flush()


def _session_secret() -> bytes:
    configured = os.getenv("AUTH_SESSION_SECRET")
    if not configured:
        try:
            configured = st.secrets.get("auth", {}).get("session_secret")
        except Exception:
            configured = None
    return str(configured or _FALLBACK_SECRET).encode("utf-8")


def issue_session_token(user_id: int, role: str) -> str:
    payload = f"{user_id}|{role}|{int(time.time())}|{secrets.token_hex(8)}"
    encoded = base64.urlsafe_b64encode(payload.encode("utf-8")).decode("ascii").rstrip("=")
    signature = hmac.new(
        _session_secret(), encoded.encode("ascii"), hashlib.sha256
    ).hexdigest()
    return f"{encoded}.{signature}"


def verify_session_token(token: str) -> tuple[int, str] | None:
    try:
        encoded, signature = token.split(".", 1)
        expected = hmac.new(
            _session_secret(), encoded.encode("ascii"), hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(signature, expected):
            return None
        padding = "=" * (-len(encoded) % 4)
        payload = base64.urlsafe_b64decode((encoded + padding).encode("ascii")).decode("utf-8")
        user_id, role, issued_at, _ = payload.split("|", 3)
        if int(issued_at) + SESSION_MAX_AGE_SECONDS < int(time.time()):
            return None
        if role not in (ROLE_USER, ROLE_ADMIN):
            return None
        return int(user_id), role
    except Exception:
        return None


def _user_snapshot(user: User) -> dict:
    return {
        "id": user.id,
        "full_name": user.full_name,
        "email": user.email,
        "role": user.role,
    }


def _clear_auth_state() -> None:
    for key in _AUTH_KEYS:
        st.session_state.pop(key, None)


def set_current_user(user: User) -> None:
    st.session_state["auth_token"] = issue_session_token(user.id, user.role)
    st.session_state["user"] = _user_snapshot(user)


def get_current_user() -> dict | None:
    token = st.session_state.get("auth_token")
    cached = st.session_state.get("user")
    if not token or not cached:
        _clear_auth_state()
        return None

    identity = verify_session_token(token)
    if identity is None or identity != (cached.get("id"), cached.get("role")):
        _clear_auth_state()
        return None

    initialize_database()
    with database_session() as session:
        user = session.get(User, cached["id"])
    if user is None or not user.is_active or user.role != cached["role"]:
        _clear_auth_state()
        return None

    st.session_state["user"] = _user_snapshot(user)
    return st.session_state["user"]


def logout_user() -> None:
    for key in _AUTH_KEYS + _USER_STATE_KEYS:
        st.session_state.pop(key, None)


def require_role(required_role: str | set[str], *, login_page: str | None = None) -> dict:
    user = get_current_user()
    if user is None:
        st.warning("Please log in to continue.")
        if login_page:
            st.query_params["page"] = login_page
        st.stop()
    allowed = {required_role} if isinstance(required_role, str) else set(required_role)
    if user["role"] not in allowed:
        st.error("Access denied: you do not have permission to view this page.")
        st.stop()
    return user
