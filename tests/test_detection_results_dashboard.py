"""Tests for image, video, and webcam results analytics presentation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from streamlit.testing.v1 import AppTest

from app.detection import Detection, run_analysis
from database.models import Base
from app.ui.results import DetectionResult

from auth_helpers import set_page, sign_in

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "app1.py"


@pytest.fixture()
def isolated_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import database.connection as connection
    import database.repository as repository

    engine = create_engine(
        f"sqlite:///{(tmp_path / 'results_dashboard.db').as_posix()}",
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


def _png_bytes() -> bytes:
    encoded, buffer = cv2.imencode(".png", np.zeros((8, 8, 3), dtype=np.uint8))
    assert encoded
    return buffer.tobytes()


def _result(source: str) -> DetectionResult:
    detections = [
        Detection((0, 0, 1, 1), 0.62, 100, 100),
        Detection((0, 0, 10, 10), 0.82, 100, 100),
    ]
    analysis = run_analysis(detections)
    return DetectionResult(
        source_type=source,
        filename=f"sample.{ 'mp4' if source == 'Video' else 'jpg' }" if source != "Webcam" else None,
        counts={"total": 2, "minor": 1, "moderate": 1, "severe": 0},
        analysis=analysis,
        confidence_average=0.72,
        confidence_count=2,
        processing_seconds=1.5,
        processing_fps=4 / 1.5,
        frame_count=4,
        original_media=b"video sample" if source == "Video" else _png_bytes(),
        original_media_type="video" if source == "Video" else "image",
        annotated_image=_png_bytes(),
        annotated_filename=f"{source.lower()}-annotated.png",
    )


@pytest.mark.parametrize("source", ["Image", "Video", "Webcam"])
def test_results_dashboard_shows_detector_outputs_for_each_source(
    isolated_database, source: str
) -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=120)
    set_page(app, "demo")
    sign_in(app)
    app.session_state["studio_result"] = _result(source)
    app.run()

    assert not app.exception
    assert [(metric.label, metric.value) for metric in app.metric] == [
        ("Pothole detections", "2"),
        ("Severe", "0"),
        ("Moderate", "1"),
        ("Minor", "1"),
        ("Average confidence", "72.0%"),
    ]
    rendered_markup = "\n".join(str(element.value) for element in app.markdown)
    assert "Results &amp; Analytics" in rendered_markup
    assert "Severity distribution" in rendered_markup
    assert "1 moderate" in rendered_markup
    assert "Severe" in rendered_markup
    assert "Detection output comparison" in rendered_markup
    assert any(f"Source: {source}" in element.value for element in app.caption)
    assert any(button.label == "Download annotated image" for button in app.get("download_button"))
    assert any(button.label == "Clear Results" for button in app.button)
    assert any("1.50 s" in element.value for element in app.markdown)
    assert any("2 detected object(s)" in element.value for element in app.caption)


def test_results_dashboard_handles_empty_output_and_clear_action(isolated_database) -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=120)
    set_page(app, "demo")
    sign_in(app)
    app.session_state["studio_result"] = DetectionResult(
        source_type="Image",
        filename="empty-road.jpg",
        counts={"total": 0, "minor": 0, "moderate": 0, "severe": 0},
        analysis=run_analysis([]),
        confidence_average=None,
        confidence_count=0,
        processing_seconds=None,
        processing_fps=None,
        frame_count=None,
        original_media=None,
        original_media_type="image",
        annotated_image=None,
        annotated_filename=None,
    )
    app.run()
    assert not app.exception
    assert app.metric[-1].value == "Unavailable"
    assert any("Unavailable — no detections to score." in item.value for item in app.caption)

    next(button for button in app.button if button.label == "Clear Results").click()
    app.run()
    assert not app.exception
    assert app.session_state["studio_result"] is None
    assert any("No completed analysis yet" in item.value for item in app.markdown)
