"""Documented rule-based complaint priority scoring (not an AI prediction)."""

from __future__ import annotations

import json
import os
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from database.models import Complaint, PotholeDetection
from services.duplicate_detection_service import (
    configured_radius_km,
    find_possible_duplicates,
)

SEVERITY_POINTS = {"Severe": 35, "Moderate": 20, "Minor": 8}
CONFIDENCE_BANDS = ((0.90, 20), (0.75, 14), (0.60, 8), (0.00, 2))
POTHOL_COUNT_BANDS = ((5, 15), (3, 10), (2, 5))
VERIFIED_REPORT_BANDS = ((3, 15), (1, 8))
DEFAULT_HIGH_MIN = 65
DEFAULT_MEDIUM_MIN = 35
VERIFIED_STATUSES = ("Verified", "In Progress", "Resolved")

PRIORITY_RULES = {
    "Severity": "Severe +35, Moderate +20, Minor +8",
    "Detection confidence": ">=0.90 +20, >=0.75 +14, >=0.60 +8, otherwise +2",
    "Potholes in session": "5+ +15, 3+ +10, 2+ +5, otherwise +0",
    "Similar verified reports": "3+ +15, 1+ +8, otherwise +0",
    "Location quality": "Verified GPS within 10m +15; verified or within 25m +10; text location +5",
    "Classification": "High Priority >= configured 65, Medium Priority >= configured 35, otherwise Low Priority",
}


class PriorityServiceError(ValueError):
    """Raised when priority scoring inputs are invalid."""


def configured_thresholds() -> tuple[int, int]:
    try:
        high = int(os.getenv("POTHOLE_HIGH_PRIORITY_MIN", str(DEFAULT_HIGH_MIN)))
    except ValueError:
        high = DEFAULT_HIGH_MIN
    try:
        medium = int(os.getenv("POTHOLE_MEDIUM_PRIORITY_MIN", str(DEFAULT_MEDIUM_MIN)))
    except ValueError:
        medium = DEFAULT_MEDIUM_MIN
    if not 0 < medium <= high:
        medium, high = DEFAULT_MEDIUM_MIN, DEFAULT_HIGH_MIN
    return high, medium


def _band_points(value: float | int, bands: tuple[tuple[float, int], ...]) -> int:
    for threshold, points in bands:
        if value >= threshold:
            return points
    return 0


def session_pothole_count(session: Session, detection: PotholeDetection | None) -> int:
    if detection is None:
        return 1
    count = None
    if detection.session_id:
        count = session.scalar(
            select(func.count())
            .select_from(PotholeDetection)
            .where(PotholeDetection.session_id == detection.session_id)
        )
    return max(1, int(count or 1))


def similar_verified_report_count(
    session: Session,
    *,
    latitude: float | None,
    longitude: float | None,
    exclude_complaint_id: str | None = None,
) -> int:
    if latitude is None or longitude is None:
        return 0
    candidates = find_possible_duplicates(
        session,
        latitude=latitude,
        longitude=longitude,
        radius_km=configured_radius_km(),
        exclude_complaint_id=exclude_complaint_id,
    )
    return sum(1 for item in candidates if item["status"] in VERIFIED_STATUSES)


def calculate_priority_score(
    session: Session,
    *,
    severity: str | None,
    confidence: float | None,
    pothole_count: int,
    verified_report_count: int,
    location_verified: bool,
    gps_accuracy_m: float | None,
    road_name: str | None = None,
    city: str | None = None,
    state: str | None = None,
) -> dict[str, Any]:
    """Apply documented rules and return score, band, and breakdown."""
    severity_key = (severity or "Minor").strip().casefold()
    severity_points = next(
        (points for name, points in SEVERITY_POINTS.items() if name.casefold() == severity_key),
        SEVERITY_POINTS["Minor"],
    )
    confidence_points = _band_points(float(confidence or 0.0), CONFIDENCE_BANDS)
    pothole_points = _band_points(max(1, int(pothole_count)), POTHOL_COUNT_BANDS)
    verified_points = _band_points(
        max(0, int(verified_report_count)), VERIFIED_REPORT_BANDS
    )
    if location_verified and gps_accuracy_m is not None and gps_accuracy_m <= 10:
        location_points = 15
        location_detail = "verified GPS within 10m"
    elif location_verified or (
        gps_accuracy_m is not None and gps_accuracy_m <= 25
    ):
        location_points = 10
        location_detail = "verified GPS or within 25m"
    elif any((road_name, city, state)):
        location_points = 5
        location_detail = "text location supplied"
    else:
        location_points = 0
        location_detail = "no reliable location information"

    breakdown = [
        {"rule": "Severity", "points": severity_points, "detail": severity or "Minor"},
        {"rule": "Detection confidence", "points": confidence_points, "detail": str(confidence or 0.0)},
        {"rule": "Potholes in session", "points": pothole_points, "detail": str(pothole_count)},
        {"rule": "Similar verified reports", "points": verified_points, "detail": str(verified_report_count)},
        {"rule": "Location quality", "points": location_points, "detail": location_detail},
    ]
    score = min(100, sum(item["points"] for item in breakdown))
    high_min, medium_min = configured_thresholds()
    if score >= high_min:
        label = "High Priority"
        stored = "High"
    elif score >= medium_min:
        label = "Medium Priority"
        stored = "Normal"
    else:
        label = "Low Priority"
        stored = "Low"
    return {
        "score": score,
        "label": label,
        "stored_priority": stored,
        "breakdown": breakdown,
        "rules": PRIORITY_RULES,
        "thresholds": {"high": high_min, "medium": medium_min},
        "is_rule_based": True,
    }


def priority_for_complaint(
    session: Session,
    detection: PotholeDetection | None,
    *,
    severity: str | None,
    confidence: float | None,
    latitude: float | None,
    longitude: float | None,
    road_name: str | None,
    city: str | None,
    state: str | None,
    exclude_complaint_id: str | None = None,
) -> dict[str, Any]:
    count = session_pothole_count(session, detection)
    verified_count = similar_verified_report_count(
        session,
        latitude=latitude,
        longitude=longitude,
        exclude_complaint_id=exclude_complaint_id,
    )
    result = calculate_priority_score(
        session,
        severity=severity,
        confidence=confidence,
        pothole_count=count,
        verified_report_count=verified_count,
        location_verified=bool(detection and detection.location_verified),
        gps_accuracy_m=detection.gps_accuracy_m if detection else None,
        road_name=road_name,
        city=city,
        state=state,
    )
    result["reported_pothole_count"] = count
    result["similar_verified_reports"] = verified_count
    return result


def serialize_breakdown(result: dict[str, Any]) -> str:
    return json.dumps(
        {
            "score": result["score"],
            "label": result["label"],
            "thresholds": result["thresholds"],
            "breakdown": result["breakdown"],
        }
    )
