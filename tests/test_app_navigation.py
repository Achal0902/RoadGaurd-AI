"""Navigation and page-shell regression tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from streamlit.testing.v1 import AppTest

from database.models import Base

from app.ui.components import NAV_PAGE_STATE_KEY
from auth_helpers import set_page, sign_in

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "app1.py"

_PAGE_TITLES = {
    "home": "ROADGUARD",
    "demo": "AI Detection Studio",
    "history": "Detection History",
    "routes": "Safe Route Recommendation",
    "reports": "Analytics &amp; Community Reports",
    "about": "About RoadGuard AI",
}

_ROUTE_LABELS = {
    "home": "Home",
    "demo": "Start Detection",
    "history": "Detection History",
    "routes": "Safe Routes",
    "reports": "Analytics & Reports",
    "about": "About Project",
}


@pytest.fixture()
def isolated_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import database.connection as connection
    import database.repository as repository

    engine = create_engine(
        f"sqlite:///{(tmp_path / 'navigation.db').as_posix()}",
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
    yield
    engine.dispose()


def _app() -> AppTest:
    return AppTest.from_file(str(APP_PATH), default_timeout=120)


def test_navigation_reaches_all_implemented_pages_and_preserves_session_state(
    isolated_database,
) -> None:
    app = _app()
    app.session_state["navigation_probe"] = "preserved"
    sign_in(app)

    for route, expected_title in _PAGE_TITLES.items():
        set_page(app, route)
        app.run()

        assert not app.exception
        assert app.session_state["navigation_probe"] == "preserved"
        assert app.session_state[NAV_PAGE_STATE_KEY] == route
        markup = "\n".join(str(element.value) for element in app.markdown)
        labels = [button.label for button in app.button]
        assert expected_title in markup
        assert not any("▸" in label for label in labels)
        assert "ROADGUARD AI" in markup


def test_unknown_route_returns_to_dashboard(isolated_database) -> None:
    app = _app()
    set_page(app, "not-a-page")
    app.run()

    assert not app.exception
    markup = "\n".join(str(element.value) for element in app.markdown)
    labels = [button.label for button in app.button]
    assert "ROADGUARD" in markup
    assert app.session_state[NAV_PAGE_STATE_KEY] == "home"
    assert not any("▸" in label for label in labels)

    stale = _app()
    stale.session_state[NAV_PAGE_STATE_KEY] = "demo"
    stale.run()
    stale_markup = "\n".join(str(element.value) for element in stale.markdown)
    assert not stale.exception
    assert "Smarter Roads." in stale_markup
    assert stale.session_state[NAV_PAGE_STATE_KEY] == "home"
