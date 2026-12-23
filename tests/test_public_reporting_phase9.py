"""Persistence, validation, review, and analytics tests for public reports."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker
from streamlit.testing.v1 import AppTest

from database.models import Base, PotholeDetection
from services import reporting

from auth_helpers import set_page, sign_in

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "app1.py"


@pytest.fixture()
def isolated_reports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import database.connection as connection
    import database.report_repository as report_repository

    engine = create_engine(
        f"sqlite:///{(tmp_path / 'reports.db').as_posix()}",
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
    monkeypatch.setattr(report_repository, "initialize_database", lambda: None)
    monkeypatch.setattr(
        reporting, "__file__", str(tmp_path / "services" / "reporting.py")
    )
    monkeypatch.delenv("POTHOLE_REPORT_DUPLICATE_RADIUS_M", raising=False)
    yield engine
    engine.dispose()


def _submit(**overrides):
    values = {
        "severity": "Moderate",
        "description": "Pothole near the northbound curb.",
        "location_source": "Unavailable",
    }
    values.update(overrides)
    return reporting.submit_report(**values)


def test_submission_is_persisted_separately_and_supports_missing_gps(isolated_reports):
    report, candidates = _submit()

    assert candidates == []
    assert report["status"] == "Pending"
    assert report["latitude"] is None
    assert report["longitude"] is None
    assert report["location_source"] == "Unavailable"
    assert report["duplicate_candidate_ids"] == []

    with isolated_reports.connect() as connection:
        detection_count = connection.scalar(
            select(func.count()).select_from(PotholeDetection)
        )
    assert detection_count == 0
    assert reporting.report_statistics([report])["pending"] == 1


def test_location_validation_and_duplicate_candidates(isolated_reports, monkeypatch):
    monkeypatch.setenv("POTHOLE_REPORT_DUPLICATE_RADIUS_M", "40")
    timestamp_ms = 1_700_000_000_000
    first, _ = _submit(
        location_source="Manual",
        latitude=37.4219999,
        longitude=-122.0840575,
        gps_timestamp_ms=timestamp_ms,
    )
    second, candidates = _submit(
        location_source="Manual",
        latitude=37.42201,
        longitude=-122.08405,
        gps_timestamp_ms=timestamp_ms,
    )

    assert candidates
    assert candidates[0]["report_id"] == first["report_id"]
    assert second["duplicate_candidate_ids"] == [first["report_id"]]
    assert second["gps_accuracy_m"] is None
    assert second["gps_timestamp"] is not None
    assert len(reporting.list_reports()) == 2


@pytest.mark.parametrize(
    "overrides",
    [
        {"latitude": 91.0, "longitude": 0.0, "location_source": "Manual"},
        {"latitude": 10.0, "longitude": 20.0, "location_source": "Unavailable"},
        {"latitude": 10.0, "longitude": None, "location_source": "Manual"},
        {"severity": "Critical"},
        {"description": "  "},
    ],
)
def test_invalid_report_data_is_rejected(isolated_reports, overrides):
    with pytest.raises(ValueError):
        _submit(**overrides)


def test_browser_gps_requires_and_validates_accuracy_and_timestamp(isolated_reports):
    with pytest.raises(ValueError, match="requires accuracy"):
        _submit(
            location_source="Browser GPS",
            latitude=37.0,
            longitude=-122.0,
        )
    with pytest.raises(ValueError):
        _submit(
            location_source="Browser GPS",
            latitude=37.0,
            longitude=-122.0,
            gps_accuracy_m=float("nan"),
            gps_timestamp_ms=1_700_000_000_000,
        )

    report, _ = _submit(
        location_source="Browser GPS",
        latitude=37.0,
        longitude=-122.0,
        gps_accuracy_m=8.5,
        gps_timestamp_ms=1_700_000_000_000,
    )
    assert report["gps_accuracy_m"] == 8.5
    assert report["gps_timestamp"] is not None


def test_image_validation_storage_csv_and_analytics(isolated_reports):
    success, image_bytes = cv2.imencode(
        ".png", np.full((12, 12, 3), 127, dtype=np.uint8)
    )
    assert success
    report, _ = _submit(
        severity="Severe",
        location_source="Manual",
        latitude=28.6139,
        longitude=77.2090,
        gps_timestamp_ms=1_700_000_000_000,
        image_bytes=image_bytes.tobytes(),
    )
    stored_path = Path(reporting.__file__).resolve().parents[1] / report["image_reference"]
    assert stored_path.is_file()
    assert b"report_id" in reporting.report_csv([report])
    assert reporting.report_risk_rows([report]) == []
    with pytest.raises(ValueError, match="not a supported"):
        _submit(image_bytes=b"not an image")
    with pytest.raises(ValueError, match="empty"):
        _submit(image_bytes=b"")


def test_reviewer_secret_and_status_workflow(isolated_reports, monkeypatch):
    report, _ = _submit(
        severity="Severe",
        location_source="Manual",
        latitude=28.6139,
        longitude=77.2090,
        gps_timestamp_ms=1_700_000_000_000,
    )
    monkeypatch.delenv("POTHOLE_REPORT_REVIEW_PASSWORD", raising=False)
    with pytest.raises(reporting.ReportAuthorizationError):
        reporting.review_report_status(
            report["report_id"], "Verified", "reviewer", "wrong"
        )

    monkeypatch.setenv("POTHOLE_REPORT_REVIEW_PASSWORD", "configured-test-secret")
    with pytest.raises(reporting.ReportAuthorizationError):
        reporting.review_report_status(
            report["report_id"], "Verified", "reviewer", "wrong"
        )
    verified = reporting.review_report_status(
        report["report_id"], "Verified", "reviewer", "configured-test-secret"
    )
    assert verified["status"] == "Verified"
    resolved = reporting.review_report_status(
        report["report_id"], "Resolved", "reviewer", "configured-test-secret"
    )
    assert resolved["status"] == "Resolved"
    assert resolved["reviewed_by"] == "reviewer"
    assert reporting.report_risk_rows([resolved])[0]["risk_level"] == "High"
    assert reporting.build_report_heatmap([resolved]) is not None
    with pytest.raises(reporting.ReportTransitionError, match="Cannot change report status"):
        reporting.review_report_status(
            report["report_id"], "Verified", "reviewer", "configured-test-secret"
        )


def test_streamlit_report_page_can_submit_without_gps(isolated_reports):
    app = AppTest.from_file(str(APP_PATH), default_timeout=120)
    set_page(app, "reports")
    sign_in(app)
    app.run()
    assert not app.exception

    app.text_area[0].set_value("Raised manhole cover near the intersection.")
    submit_button = next(
        button for button in app.button if button.label == "Submit public report"
    )
    submit_button.click()
    app.run()

    assert not app.exception
    assert any("Report submitted as Pending" in item.value for item in app.success)
    saved_reports = reporting.list_reports()
    assert len(saved_reports) == 1
    assert saved_reports[0]["location_source"] == "Unavailable"
    assert saved_reports[0]["latitude"] is None
