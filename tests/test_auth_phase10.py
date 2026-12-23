from pathlib import Path

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from streamlit.testing.v1 import AppTest

from app import auth
import database.connection as connection
from database.models import Base, User

from app.ui.components import NAV_PAGE_STATE_KEY
from auth_helpers import set_page

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "app1.py"


@pytest.fixture()
def auth_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    engine = create_engine(
        f"sqlite:///{(tmp_path / 'auth_phase10.db').as_posix()}",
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
    monkeypatch.setenv("AUTH_SESSION_SECRET", "phase10-test-session-secret")
    monkeypatch.setenv("ADMIN_EMAIL", "admin@roadguard.test")
    monkeypatch.setenv("ADMIN_PASSWORD", "AdminPass123")
    monkeypatch.setenv("ADMIN_NAME", "Phase Ten Admin")
    yield
    engine.dispose()


def _page(app: AppTest) -> str:
    return str(app.session_state.get(NAV_PAGE_STATE_KEY, "home"))


def _app(page: str) -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=120)
    set_page(app, page)
    return app


def _stored_user(email: str) -> User:
    with connection.database_session() as session:
        return session.execute(
            select(User).where(User.email == email)
        ).scalar_one()


def test_register_new_user_through_registration_page(auth_database):
    app = _app("register")
    app.run()
    assert not app.exception

    app.text_input[0].set_value("Asha Kumari")
    app.text_input[1].set_value("asha@roadguard.test")
    app.text_input[2].set_value("9876543210")
    app.text_input[3].set_value("StrongPass123")
    app.text_input[4].set_value("StrongPass123")
    app.text_input[5].set_value("Patna")
    next(button for button in app.button if button.label == "Register").click()
    app.run()

    assert not app.exception
    assert _page(app) == "login"
    user = _stored_user("asha@roadguard.test")
    assert user.full_name == "Asha Kumari"
    assert user.mobile == "9876543210"
    assert user.address == "Patna"
    assert user.role == auth.ROLE_USER
    assert user.password_hash != "StrongPass123"


def test_user_login_dashboard_display_and_logout(auth_database):
    auth.register_user("Asha Kumari", "asha@roadguard.test", "9876543210", "StrongPass123")
    app = _app("login")
    app.run()

    app.text_input[0].set_value("asha@roadguard.test")
    app.text_input[1].set_value("StrongPass123")
    next(button for button in app.button if button.label == "Login").click()
    app.run()

    assert not app.exception
    assert _page(app) == "dashboard"
    markup = "\n".join(str(item.value) for item in app.markdown)
    assert "Welcome, Asha Kumari" in markup
    assert "Asha Kumari" in markup
    assert "USER" in markup

    next(button for button in app.button if button.label == "Logout").click()
    app.run()

    assert not app.exception
    assert _page(app) == "home"
    assert "auth_token" not in app.session_state
    assert "user" not in app.session_state


def test_admin_login_reaches_admin_dashboard(auth_database):
    auth.ensure_admin()
    app = _app("admin_login")
    app.run()

    app.text_input[0].set_value("admin@roadguard.test")
    app.text_input[1].set_value("AdminPass123")
    next(button for button in app.button if button.label == "Login").click()
    app.run()

    assert not app.exception
    assert _page(app) == "admin_dashboard"
    assert any("Admin Dashboard" in item.value for item in app.markdown)
    assert any("Create administrator" in item.value for item in app.markdown)
    assert app.session_state["user"]["role"] == auth.ROLE_ADMIN


def test_user_cannot_access_admin_pages_even_with_tampered_session_state(auth_database):
    user = auth.register_user("Asha Kumari", "asha@roadguard.test", "9876543210", "StrongPass123")
    app = _app("admin_dashboard")
    app.session_state["user"] = {
        "id": user.id,
        "full_name": user.full_name,
        "email": user.email,
        "role": auth.ROLE_USER,
    }
    app.session_state["auth_token"] = auth.issue_session_token(user.id, user.role)
    app.run()

    assert not app.exception
    assert any("Access denied" in item.value for item in app.error)
    assert not any("Admin Dashboard" in item.value for item in app.markdown)

    app.session_state["user"] = {**app.session_state["user"], "role": auth.ROLE_ADMIN}
    app.run()

    assert not app.exception
    assert _page(app) == "admin_login"
    assert any("Admin login required" in item.value for item in app.warning)
    assert "auth_token" not in app.session_state


def test_duplicate_email_registration_is_rejected(auth_database):
    auth.register_user("Asha Kumari", "asha@roadguard.test", "9876543210", "StrongPass123")
    with pytest.raises(auth.AuthenticationError, match="already exists"):
        auth.register_user("Another User", "asha@roadguard.test", "9876543211", "OtherPass123")
    with pytest.raises(auth.AuthenticationError, match="already exists"):
        auth.register_user("Another User", "ASHA@roadguard.test", "9876543211", "OtherPass123")


def test_password_hash_is_bcrypt_and_not_plain_text(auth_database):
    auth.register_user("Asha Kumari", "asha@roadguard.test", "9876543210", "StrongPass123")
    stored = _stored_user("asha@roadguard.test").password_hash

    assert stored.startswith(("$2a$", "$2b$", "$2y$"))
    assert stored != "StrongPass123"
    assert auth.verify_password("StrongPass123", stored)
    assert not auth.verify_password("WrongPass123", stored)


def test_only_admin_can_create_additional_admin_accounts(auth_database):
    user = auth.register_user("Asha Kumari", "asha@roadguard.test", "9876543210", "StrongPass123")
    with pytest.raises(PermissionError, match="Only administrators"):
        auth.create_admin_user(user, "Rogue Admin", "rogue@roadguard.test", "9876543211", "RoguePass123")

    admin = auth.ensure_admin() or auth.login_user("admin@roadguard.test", "AdminPass123")
    created = auth.create_admin_user(
        admin,
        "Second Admin",
        "second@roadguard.test",
        "9876543212",
        "SecondPass123",
    )
    assert created.role == auth.ROLE_ADMIN
    assert _stored_user("second@roadguard.test").role == auth.ROLE_ADMIN
