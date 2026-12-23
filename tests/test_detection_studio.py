"""UI smoke tests for the Detection Studio workspaces."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from streamlit.testing.v1 import AppTest

from database.models import Base

from auth_helpers import set_page, sign_in

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "app1.py"


@pytest.fixture()
def isolated_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import database.connection as connection
    import database.repository as repository

    engine = create_engine(
        f"sqlite:///{(tmp_path / 'detection_studio.db').as_posix()}",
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


def _studio_app() -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=120)
    set_page(app, "demo")
    sign_in(app)
    return app


def test_detection_studio_modes_render_without_starting_detection(isolated_database) -> None:
    app = _studio_app()
    app.run()
    assert not app.exception

    mode_options = app.radio[0].options
    assert len(mode_options) == 3
    expected_buttons = (
        ("Analyze Image", "Clear Image"),
        ("Analyze Video", "Clear Video"),
        ("▶  Start Webcam", "⏹  Stop Webcam"),
    )

    for mode, button_labels in zip(mode_options, expected_buttons):
        app.radio[0].set_value(mode)
        app.run()
        assert not app.exception
        rendered_buttons = {button.label: button for button in app.button}
        assert all(label in rendered_buttons for label in button_labels)

        if "Image" in mode or "Video" in mode:
            analyze_label = button_labels[0]
            assert rendered_buttons[analyze_label].disabled
        else:
            assert rendered_buttons["⏹  Stop Webcam"].disabled
            markup = "\n".join(str(element.value) for element in app.markdown)
            assert "host machine camera" in markup
            assert "not the browser camera" in markup

    assert app.session_state["run_webcam"] is False
