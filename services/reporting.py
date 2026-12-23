"""Validation, media handling, and analytics for public pothole reports."""

from __future__ import annotations

import csv
import hmac
import json
import os
from collections import Counter
from datetime import datetime, timezone
from io import BytesIO, StringIO
from math import isfinite
from numbers import Real
from pathlib import Path
from typing import Any
from uuid import uuid4

import folium
from folium.plugins import HeatMap
from PIL import Image

from database.report_repository import (
    ReportMergeError,
    ReportNotFoundError,
    ReportTransitionError,
    create_report,
    create_report_with_merge,
    get_report,
    get_report_group,
    link_report_as_duplicate,
    list_reports,
    update_report_status,
)
from services.duplicate_detection_service import (
    configured_report_radius_m,
    report_candidates_from_records,
)
from services.geocoding import serialize_address_details
from services.gps_validation import validate_gps_coordinates

SEVERITIES = ("Minor", "Moderate", "Severe")
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
REPORT_COLUMNS = (
    "report_id", "submitted_at", "status", "severity", "description",
    "latitude", "longitude", "gps_accuracy_m", "gps_timestamp", "location_source",
    "image_reference", "duplicate_candidate_ids", "reviewed_at", "reviewed_by",
    "canonical_report_id", "is_duplicate", "linked_report_count", "merged_at",
    "merged_by",
)


def duplicate_radius_m() -> float:
    """Read the report matching radius, defaulting to 25 meters."""
    return configured_report_radius_m()


def _save_report_image(image_bytes: bytes, report_id: str) -> str:
    """Decode and normalize an uploaded image, using a generated storage name."""
    if not isinstance(image_bytes, bytes):
        raise ValueError("The uploaded image must be binary data.")
    if not image_bytes:
        raise ValueError("The uploaded image is empty.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Images must be 10 MB or smaller.")
    try:
        with Image.open(BytesIO(image_bytes)) as uploaded_image:
            width, height = uploaded_image.size
            if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                raise ValueError("Images must not exceed 40 megapixels.")
            uploaded_image.verify()
        with Image.open(BytesIO(image_bytes)) as uploaded_image:
            normalized_image = uploaded_image.convert("RGB")
    except (OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise ValueError("The uploaded file is not a supported, readable image.") from exc
    root = Path(__file__).resolve().parents[1]
    media_dir = root / "data" / "reports"
    media_dir.mkdir(parents=True, exist_ok=True)
    destination = media_dir / f"{report_id}.png"
    normalized_image.save(destination, format="PNG", optimize=True)
    return destination.relative_to(root).as_posix()


def _duplicate_candidates(
    reports: list[dict[str, Any]],
    latitude: float | None,
    longitude: float | None,
    radius_m: float,
) -> list[dict[str, Any]]:
    return report_candidates_from_records(
        reports,
        latitude=latitude,
        longitude=longitude,
        radius_m=radius_m,
    )


def submit_report(
    *,
    severity: str,
    description: str,
    location_source: str,
    latitude: float | None = None,
    longitude: float | None = None,
    gps_accuracy_m: float | None = None,
    gps_timestamp_ms: float | None = None,
    image_bytes: bytes | None = None,
    user_id: int | None = None,
    address_details: Any = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Validate and save a public report, linking it to a canonical report if nearby."""
    if severity not in SEVERITIES:
        raise ValueError("Choose Minor, Moderate, or Severe severity.")
    if not isinstance(description, str):
        raise ValueError("Description must be text.")
    description = description.strip()
    if not description or len(description) > 2000:
        raise ValueError("Description must contain between 1 and 2000 characters.")
    allowed_sources = {"Unavailable", "Manual", "Browser GPS"}
    if location_source not in allowed_sources:
        raise ValueError("Unknown report location source.")
    if (latitude is None) != (longitude is None):
        raise ValueError("Both latitude and longitude are required for a location.")
    validated_location = None
    if latitude is None:
        if gps_accuracy_m is not None:
            raise ValueError("GPS accuracy cannot be supplied without coordinates.")
        if location_source != "Unavailable":
            raise ValueError("Location source must be Unavailable when coordinates are absent.")
    else:
        if location_source == "Unavailable":
            raise ValueError("A report with coordinates must identify its location source.")
        if (
            isinstance(latitude, bool)
            or isinstance(longitude, bool)
            or not isinstance(latitude, Real)
            or not isinstance(longitude, Real)
            or not isfinite(float(latitude))
            or not isfinite(float(longitude))
            or not -90.0 <= float(latitude) <= 90.0
            or not -180.0 <= float(longitude) <= 180.0
        ):
            raise ValueError("Report coordinates are invalid.")
        if gps_accuracy_m is not None and (
            isinstance(gps_accuracy_m, bool)
            or not isinstance(gps_accuracy_m, Real)
            or not isfinite(float(gps_accuracy_m))
            or float(gps_accuracy_m) < 0
        ):
            raise ValueError("GPS accuracy must be a finite non-negative number.")
        if location_source == "Browser GPS":
            if gps_accuracy_m is None or gps_timestamp_ms is None:
                raise ValueError("Browser GPS requires accuracy and capture timestamp.")
            try:
                validated_location = validate_gps_coordinates(
                    latitude, longitude, gps_accuracy_m, gps_timestamp_ms
                )
            except (OSError, OverflowError) as exc:
                raise ValueError("GPS timestamp is outside the supported range.") from exc
        elif gps_timestamp_ms is None:
            gps_timestamp_ms = datetime.now(timezone.utc).timestamp() * 1000
        if gps_timestamp_ms is not None and (
            isinstance(gps_timestamp_ms, bool)
            or not isinstance(gps_timestamp_ms, Real)
            or not isfinite(float(gps_timestamp_ms))
            or float(gps_timestamp_ms) < 0
        ):
            raise ValueError("GPS timestamp must be a finite non-negative number.")
        if validated_location is None:
            try:
                validated_location = validate_gps_coordinates(
                    latitude, longitude, gps_accuracy_m or 0.0, gps_timestamp_ms
                )
            except (OSError, OverflowError) as exc:
                raise ValueError("GPS timestamp is outside the supported range.") from exc

    radius = duplicate_radius_m()
    report_id = str(uuid4())
    image_reference = (
        _save_report_image(image_bytes, report_id)
        if image_bytes is not None
        else None
    )
    submitted_at = datetime.now(timezone.utc)
    try:
        record, duplicates = create_report_with_merge(
            {
                "report_id": report_id,
                "submitted_at": submitted_at,
                "severity": severity,
                "description": description,
                "latitude": latitude,
                "longitude": longitude,
                "gps_accuracy_m": gps_accuracy_m,
                "gps_timestamp": (
                    datetime.fromisoformat(validated_location.timestamp)
                    if validated_location is not None and validated_location.timestamp
                    else None
                ),
                "location_source": location_source,
                "address_details": serialize_address_details(address_details),
                "image_reference": image_reference,
                "duplicate_candidate_ids": [],
                "duplicate_radius_m": radius,
                "merged_by": "citizen-submission" if user_id is not None else "system",
            },
            actor_user_id=user_id,
        )
    except Exception:
        if image_reference:
            image_path = Path(__file__).resolve().parents[1] / image_reference
            image_path.unlink(missing_ok=True)
        raise
    return record, duplicates


class ReportAuthorizationError(PermissionError):
    """Raised when a report review request is not authorized."""


def _require_reviewer_secret(supplied_secret: str) -> None:
    expected_secret = os.getenv("POTHOLE_REPORT_REVIEW_PASSWORD", "")
    if not expected_secret or not supplied_secret or not hmac.compare_digest(
        supplied_secret, expected_secret
    ):
        raise ReportAuthorizationError("A valid configured reviewer password is required.")


def review_report_status(
    report_id: str,
    new_status: str,
    reviewer: str,
    supplied_secret: str,
) -> dict[str, Any]:
    """Enforce the configured reviewer secret before changing report status."""
    _require_reviewer_secret(supplied_secret)
    return update_report_status(report_id, new_status, reviewer)


def reject_report(
    report_id: str,
    reviewer: str,
    supplied_secret: str,
) -> dict[str, Any]:
    """Reject a canonical report and its linked submissions."""
    _require_reviewer_secret(supplied_secret)
    return update_report_status(report_id, "Rejected", reviewer)


def merge_report_as_duplicate(
    duplicate_id: str,
    canonical_id: str,
    reviewer: str,
    supplied_secret: str,
    *,
    actor_user_id: int | None = None,
) -> dict[str, Any]:
    """Link two existing public reports after explicit reviewer authorization."""
    _require_reviewer_secret(supplied_secret)
    return link_report_as_duplicate(
        duplicate_id,
        canonical_id,
        actor_user_id=actor_user_id,
        reviewer=reviewer,
    )


def _report_image_path(image_reference: str | None) -> Path | None:
    if not image_reference:
        return None
    root = Path(__file__).resolve().parents[1]
    image_path = (root / image_reference).resolve()
    if root not in image_path.parents or not image_path.is_file():
        return None
    return image_path


def report_image_path(image_reference: str | None) -> Path | None:
    """Resolve a stored report image without exposing files outside the project."""
    return _report_image_path(image_reference)


def get_report_evidence(report_id: str) -> dict[str, Any] | None:
    """Build a consolidated evidence view for a canonical report group."""
    group = get_report_group(report_id)
    if group is None:
        return None
    canonical = group["canonical"]
    canonical_id = canonical["report_id"]
    submissions: list[dict[str, Any]] = []
    for item in group["submissions"]:
        submissions.append(
            {
                "report_id": item["report_id"],
                "submitted_at": item["submitted_at"],
                "status": item["status"],
                "severity": item["severity"],
                "latitude": item["latitude"],
                "longitude": item["longitude"],
                "gps_accuracy_m": item["gps_accuracy_m"],
                "gps_timestamp": item["gps_timestamp"],
                "location_source": item["location_source"],
                "image_reference": item["image_reference"],
                "image_available": _report_image_path(item["image_reference"]) is not None,
                "yolo_detection": None,
                "yolo_confidence": None,
                "is_canonical": item["report_id"] == canonical_id,
                "is_duplicate": item["is_duplicate"],
            }
        )
    linked_ids = {item["report_id"] for item in submissions}
    candidates: list[dict[str, Any]] = []
    for candidate_id in canonical["duplicate_candidate_ids"]:
        if candidate_id in linked_ids or candidate_id == canonical_id:
            continue
        candidate = get_report(candidate_id)
        if candidate is None:
            continue
        candidates.append(
            {
                "report_id": candidate["report_id"],
                "submitted_at": candidate["submitted_at"],
                "status": candidate["status"],
                "severity": candidate["severity"],
                "latitude": candidate["latitude"],
                "longitude": candidate["longitude"],
            }
        )
    complaint = group["linked_complaint"]
    linked_complaint = None
    if complaint:
        linked_complaint = {
            "complaint_id": complaint["complaint_id"],
            "status": complaint["status"],
            "priority": complaint["priority"],
            "created_at": complaint["created_at"],
            "supporting_report_ids": json.loads(
                complaint.get("supporting_report_ids") or "[]"
            ),
        }
    return {
        "canonical_report_id": canonical_id,
        "canonical": canonical,
        "submission_count": len(submissions),
        "linked_report_count": max(0, len(submissions) - 1),
        "submissions": submissions,
        "candidates": candidates,
        "linked_complaint": linked_complaint,
    }


def report_statistics(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize public submissions without mixing them with AI detections."""
    return {
        "total": len(reports),
        "pending": sum(report["status"] == "Pending" for report in reports),
        "verified": sum(report["status"] == "Verified" for report in reports),
        "resolved": sum(report["status"] == "Resolved" for report in reports),
        "rejected": sum(report["status"] == "Rejected" for report in reports),
        "canonical": sum(not report.get("is_duplicate", False) for report in reports),
        "duplicate_submissions": sum(
            bool(report.get("is_duplicate", False)) for report in reports
        ),
        "severity": {
            severity: sum(report["severity"] == severity for report in reports)
            for severity in SEVERITIES
        },
    }


def report_csv(reports: list[dict[str, Any]]) -> bytes:
    """Export report history only, including status and review metadata."""
    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=REPORT_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    for report in reports:
        row = dict(report)
        row["duplicate_candidate_ids"] = json.dumps(
            row.get("duplicate_candidate_ids", []), separators=(",", ":")
        )
        writer.writerow(row)
    return output.getvalue().encode("utf-8-sig")


def report_risk_rows(reports: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group verified report points into a transparent report-priority score."""
    groups: dict[tuple[float, float], list[dict[str, Any]]] = {}
    for report in reports:
        if (
            report["status"] not in ("Verified", "Resolved")
            or report.get("is_duplicate", False)
            or report["latitude"] is None
            or report["longitude"] is None
        ):
            continue
        point = (round(report["latitude"], 4), round(report["longitude"], 4))
        groups.setdefault(point, []).append(report)
    results = []
    weights = {"Minor": 1, "Moderate": 2, "Severe": 3}
    for (latitude, longitude), group in groups.items():
        score = min(
            100,
            sum(weights.get(report["severity"], 0) * 20 for report in group)
            + max(0, len(group) - 1) * 10,
        )
        results.append({
            "latitude": latitude,
            "longitude": longitude,
            "report_count": len(group),
            "risk_score": score,
            "risk_level": "High" if score >= 60 else "Moderate" if score >= 30 else "Low",
            "severities": dict(Counter(report["severity"] for report in group)),
        })
    return sorted(results, key=lambda row: row["risk_score"], reverse=True)


def build_report_heatmap(reports: list[dict[str, Any]]) -> folium.Map | None:
    """Render a heatmap from verified/resolved public reports only."""
    rows = report_risk_rows(reports)
    if not rows:
        return None
    center = (
        sum(row["latitude"] for row in rows) / len(rows),
        sum(row["longitude"] for row in rows) / len(rows),
    )
    report_map = folium.Map(location=center, zoom_start=13, tiles="OpenStreetMap")
    HeatMap(
        [[row["latitude"], row["longitude"], row["report_count"]] for row in rows],
        name="Verified public report density",
        radius=18,
        blur=12,
    ).add_to(report_map)
    for row in rows:
        color = {
            "Low": "green",
            "Moderate": "orange",
            "High": "red",
        }[row["risk_level"]]
        folium.CircleMarker(
            location=(row["latitude"], row["longitude"]),
            radius=6 + min(row["report_count"], 8),
            popup=(
                "Verified public reports (not AI detections)<br>"
                f"Reports: {row['report_count']}<br>"
                f"Report priority score: {row['risk_score']}/100<br>"
                f"Priority: {row['risk_level']}"
            ),
            color=color,
            fill=True,
        ).add_to(report_map)
    folium.LayerControl().add_to(report_map)
    return report_map
