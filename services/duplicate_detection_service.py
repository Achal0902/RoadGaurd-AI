"""Rule-based discovery of possible duplicate complaints near a location."""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timedelta
from typing import Any, Iterable

from sqlalchemy import select
from sqlalchemy.orm import Session

from database.models import Complaint, PotholeReport

DEFAULT_RADIUS_KM = 0.5
DEFAULT_LOOKBACK_DAYS = 30
DEFAULT_REPORT_RADIUS_M = 25.0
ACTIVE_STATUSES = (
    "Pending Review",
    "Under Review",
    "Verified",
    "In Progress",
    "Resolved",
)
REPORT_MATCH_STATUSES = ("Pending", "Verified", "Resolved")


class DuplicateServiceError(ValueError):
    """Raised when duplicate-check inputs are invalid."""


def configured_radius_km() -> float:
    try:
        value = float(os.getenv("POTHOLE_DUPLICATE_RADIUS_KM", str(DEFAULT_RADIUS_KM)))
    except ValueError:
        return DEFAULT_RADIUS_KM
    return value if value >= 0 else DEFAULT_RADIUS_KM


def configured_lookback_days() -> int:
    try:
        value = int(os.getenv("POTHOLE_DUPLICATE_LOOKBACK_DAYS", str(DEFAULT_LOOKBACK_DAYS)))
    except ValueError:
        return DEFAULT_LOOKBACK_DAYS
    return max(1, value)


def configured_report_radius_m() -> float:
    raw = os.getenv("POTHOLE_REPORT_DUPLICATE_RADIUS_M", str(DEFAULT_REPORT_RADIUS_M))
    try:
        radius = float(raw)
    except ValueError as exc:
        raise ValueError("POTHOLE_REPORT_DUPLICATE_RADIUS_M must be a number.") from exc
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("POTHOLE_REPORT_DUPLICATE_RADIUS_M must be positive.")
    return radius


def _valid_report_location(latitude: float | None, longitude: float | None) -> bool:
    if latitude is None or longitude is None:
        return False
    if isinstance(latitude, bool) or isinstance(longitude, bool):
        return False
    try:
        lat = float(latitude)
        lon = float(longitude)
    except (TypeError, ValueError):
        return False
    return (
        math.isfinite(lat)
        and math.isfinite(lon)
        and -90.0 <= lat <= 90.0
        and -180.0 <= lon <= 180.0
    )


def report_candidates_from_records(
    reports: Iterable[dict[str, Any]],
    *,
    latitude: float | None,
    longitude: float | None,
    radius_m: float | None = None,
    exclude_report_id: str | None = None,
) -> list[dict[str, Any]]:
    if not _valid_report_location(latitude, longitude):
        return []
    radius = configured_report_radius_m() if radius_m is None else radius_m
    if not math.isfinite(radius) or radius <= 0:
        return []
    candidates: list[dict[str, Any]] = []
    for report in reports:
        report_id = report.get("report_id")
        if exclude_report_id and report_id == exclude_report_id:
            continue
        if report.get("status") not in REPORT_MATCH_STATUSES:
            continue
        if not _valid_report_location(report.get("latitude"), report.get("longitude")):
            continue
        distance_m = haversine_km(
            float(latitude),
            float(longitude),
            float(report["latitude"]),
            float(report["longitude"]),
        ) * 1000.0
        if distance_m > radius:
            continue
        candidates.append(
            {
                "report_id": report_id,
                "status": report.get("status"),
                "severity": report.get("severity"),
                "latitude": report.get("latitude"),
                "longitude": report.get("longitude"),
                "submitted_at": report.get("submitted_at"),
                "canonical_report_id": report.get("canonical_report_id"),
                "distance_m": round(distance_m, 2),
            }
        )
    return sorted(candidates, key=lambda item: item["distance_m"])


def find_possible_report_duplicates(
    session: Session,
    *,
    latitude: float | None,
    longitude: float | None,
    radius_m: float | None = None,
    exclude_report_id: str | None = None,
) -> list[dict[str, Any]]:
    if not _valid_report_location(latitude, longitude):
        return []
    statement = select(PotholeReport).where(
        PotholeReport.latitude.is_not(None),
        PotholeReport.longitude.is_not(None),
        PotholeReport.status.in_(REPORT_MATCH_STATUSES),
    )
    if exclude_report_id:
        statement = statement.where(PotholeReport.report_id != exclude_report_id)
    records = session.scalars(statement).all()
    existing = [
        {
            "report_id": record.report_id,
            "status": record.status,
            "severity": record.severity,
            "latitude": record.latitude,
            "longitude": record.longitude,
            "submitted_at": (
                record.submitted_at.isoformat() if record.submitted_at else None
            ),
            "canonical_report_id": record.canonical_report_id,
        }
        for record in records
    ]
    return report_candidates_from_records(
        existing,
        latitude=latitude,
        longitude=longitude,
        radius_m=radius_m,
        exclude_report_id=exclude_report_id,
    )


def haversine_km(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> float:
    radius_km = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)
    value = (
        math.sin(delta_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2) ** 2
    )
    return 2 * radius_km * math.asin(min(1.0, math.sqrt(value)))


def _normalized(value: str | None) -> str:
    return " ".join((value or "").strip().casefold().split())


def find_possible_duplicates(
    session: Session,
    *,
    latitude: float | None,
    longitude: float | None,
    road_name: str | None = None,
    city: str | None = None,
    status: str | None = None,
    submitted_at: datetime | None = None,
    exclude_complaint_id: str | None = None,
    radius_km: float | None = None,
) -> list[dict[str, Any]]:
    """Return nearby active complaints; never decides whether to reject a report."""
    if latitude is None or longitude is None:
        return []
    radius = configured_radius_km() if radius_km is None else radius_km
    if radius <= 0:
        return []

    reference_time = submitted_at or datetime.utcnow()
    cutoff = reference_time - timedelta(days=configured_lookback_days())
    statement = (
        select(Complaint)
        .where(
            Complaint.latitude.is_not(None),
            Complaint.longitude.is_not(None),
            Complaint.status.in_(ACTIVE_STATUSES),
            Complaint.created_at >= cutoff,
            Complaint.created_at <= reference_time,
        )
    )
    if exclude_complaint_id:
        statement = statement.where(
            Complaint.complaint_id != exclude_complaint_id
        )
    candidates = session.scalars(statement).all()

    wanted_city = _normalized(city)
    wanted_road = _normalized(road_name)
    results: list[dict[str, Any]] = []
    for item in candidates:
        distance = haversine_km(
            latitude, longitude, float(item.latitude), float(item.longitude)
        )
        if distance > radius:
            continue
        candidate_city = _normalized(item.city)
        candidate_road = _normalized(item.road_name)
        reasons = [f"within {distance:.2f} km", f"status: {item.status}"]
        if wanted_city and candidate_city:
            if wanted_city != candidate_city:
                continue
            reasons.append("same city")
        if wanted_road and candidate_road:
            if wanted_road != candidate_road:
                continue
            reasons.append("same road / area")
        results.append(
            {
                "complaint_id": item.complaint_id,
                "title": item.title,
                "status": item.status,
                "severity": item.severity,
                "city": item.city,
                "road_name": item.road_name,
                "latitude": item.latitude,
                "longitude": item.longitude,
                "distance_km": round(distance, 2),
                "created_at": item.created_at.isoformat(),
                "reason": "; ".join(reasons),
            }
        )
    results.sort(key=lambda value: value["distance_km"])
    return results


def candidate_ids(items: Iterable[dict[str, Any]]) -> list[str]:
    return [item["complaint_id"] for item in items]


def parse_candidate_ids(raw: str | None) -> list[str]:
    if not raw:
        return []
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return []
    return [str(item) for item in value] if isinstance(value, list) else []
