"""Read-only API routes for public reports and merge evidence."""

from __future__ import annotations

import hmac
import os

from fastapi import APIRouter, Header, HTTPException, status

from database.report_repository import get_report
from services.reporting import get_report_evidence

router = APIRouter(prefix="/api", tags=["reports"])


@router.get("/reports/{report_id}")
def get_report_record(report_id: str) -> dict[str, object]:
    record = get_report(report_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Public report not found.",
        )
    record.pop("user_id", None)
    return record


@router.get("/reports/{report_id}/evidence")
def get_report_merge_evidence(
    report_id: str,
    x_review_secret: str | None = Header(default=None),
) -> dict[str, object]:
    expected_secret = os.getenv("POTHOLE_REPORT_REVIEW_PASSWORD", "")
    if not expected_secret or not x_review_secret or not hmac.compare_digest(
        x_review_secret, expected_secret
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="A valid configured reviewer password is required.",
        )
    evidence = get_report_evidence(report_id)
    if evidence is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Public report not found.",
        )
    return evidence
