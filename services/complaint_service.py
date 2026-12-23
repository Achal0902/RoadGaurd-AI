"""Complaint workflow built from persisted AI detection records."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Iterable, Mapping

from sqlalchemy import select

from database.complaint_repository import (
    PRIORITIES,
    complaint_to_dict,
    create_complaint,
    existing_complaint_for_detection,
    list_complaints_for_user,
)
from database.connection import database_session
from database.models import AuditLog, Complaint, PotholeDetection
from database.repository import filter_detection_history, get_detection
from services.complaint_evidence import (
    resolve_evidence_path,
    save_complaint_evidence,
    save_original_evidence,
)
from services.duplicate_detection_service import (
    candidate_ids as collect_duplicate_candidate_ids,
)
from services.duplicate_detection_service import find_possible_duplicates
from services.geocoding import serialize_address_details
from services.priority_service import priority_for_complaint, serialize_breakdown


class ComplaintServiceError(ValueError):
    """Raised when a complaint cannot be created from the supplied detection."""


class ComplaintAuthorizationError(PermissionError):
    """Raised when the caller may not file this complaint."""


def _format_number(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f}"


def default_complaint_title(detection: Mapping[str, Any]) -> str:
    severity = detection.get("severity") or "Detected"
    source = detection.get("source_type") or "AI"
    return f"{severity} pothole detected via {source}"


def default_complaint_description(detection: Mapping[str, Any]) -> str:
    latitude = detection.get("latitude")
    longitude = detection.get("longitude")
    coordinates = (
        f"{_format_number(latitude, 6)}, {_format_number(longitude, 6)}"
        if latitude is not None and longitude is not None
        else "Unavailable"
    )
    return (
        f"AI detection {detection.get('detection_id', 'N/A')} recorded a "
        f"{detection.get('severity', 'N/A').lower()} pothole from "
        f"{detection.get('source_type', 'AI')} analysis.\n"
        f"Confidence: {_format_number(detection.get('confidence'))}\n"
        f"Road condition: {detection.get('road_condition') or 'N/A'}\n"
        f"Risk level: {detection.get('risk_level') or 'N/A'}\n"
        f"Detected at: {detection.get('timestamp') or 'N/A'}\n"
        f"Location source: {detection.get('location_source') or 'N/A'}\n"
        f"Coordinates: {coordinates}\n"
        f"GPS accuracy: {detection.get('gps_accuracy_m') or 'N/A'} m"
    )


def recent_detections_for_sessions(
    session_ids: list[str] | tuple[str, ...] | None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    if limit < 1:
        raise ComplaintServiceError("limit must be positive")
    unique_ids = [value for value in dict.fromkeys(session_ids or []) if value]
    detections: dict[str, dict[str, Any]] = {}
    for session_id in unique_ids:
        for detection in filter_detection_history(session_id=session_id, limit=limit):
            detections[detection["detection_id"]] = detection
    return sorted(
        detections.values(),
        key=lambda item: item.get("timestamp") or "",
        reverse=True,
    )[:limit]


def possible_duplicates_for_detection(
    detection: Mapping[str, Any],
    *,
    road_name: str | None = None,
    city: str | None = None,
) -> list[dict[str, Any]]:
    with database_session() as session:
        return find_possible_duplicates(
            session,
            latitude=detection.get("latitude"),
            longitude=detection.get("longitude"),
            road_name=road_name,
            city=city,
        )


def file_complaint(
    *,
    actor: Mapping[str, Any],
    detection_id: str,
    title: str,
    description: str,
    road_name: str | None = None,
    city: str | None = None,
    state: str | None = None,
    priority: str = "auto",
    annotated_image_bytes: bytes | None = None,
    original_media_bytes: bytes | None = None,
    original_media_type: str = "image",
    allowed_session_ids: list[str] | tuple[str, ...] | None = None,
    allow_duplicate: bool = False,
) -> dict[str, Any]:
    if not actor or actor.get("role") != "USER":
        raise ComplaintAuthorizationError("Only signed-in users can file complaints.")

    detection = get_detection(detection_id)
    if detection is None:
        raise ComplaintServiceError("The selected AI detection no longer exists.")
    if allowed_session_ids is not None:
        allowed = set(allowed_session_ids)
        if detection.get("session_id") not in allowed:
            raise ComplaintAuthorizationError("That detection is not in your current session.")

    if not str(title or "").strip():
        raise ComplaintServiceError("A complaint title is required.")
    if not str(description or "").strip():
        raise ComplaintServiceError("Complaint details are required.")

    from app.notifications import notify_admins_new_complaint, notify_user_complaint_submitted

    with database_session() as session:
        user_id = int(actor["id"])
        if existing_complaint_for_detection(session, user_id, detection_id) is not None:
            raise ComplaintServiceError("A complaint for this detection has already been filed.")

        if annotated_image_bytes is not None:
            evidence_path = None
        else:
            evidence_path = detection.get("annotated_image_reference")
            if not evidence_path or resolve_evidence_path(evidence_path) is None:
                raise ComplaintServiceError(
                    "Annotated evidence is unavailable. Re-run the detection or open its result."
                )

        detection_record = session.get(PotholeDetection, detection_id)
        possible_duplicates = find_possible_duplicates(
            session,
            latitude=detection.get("latitude"),
            longitude=detection.get("longitude"),
            road_name=road_name,
            city=city,
        )
        if possible_duplicates and not allow_duplicate:
            ids = ", ".join(collect_duplicate_candidate_ids(possible_duplicates))
            raise ComplaintServiceError(
                f"Possible duplicate complaints found: {ids}. "
                "Confirm that this report is different to continue."
            )

        priority_data = priority_for_complaint(
            session,
            detection_record,
            severity=detection.get("severity"),
            confidence=detection.get("confidence"),
            latitude=detection.get("latitude"),
            longitude=detection.get("longitude"),
            road_name=road_name,
            city=city,
            state=state,
        )
        automatic = str(priority or "auto").strip().casefold() in {
            "auto", "automatic", "rule-based", "rule_based",
        }
        if automatic:
            stored_priority = priority_data["stored_priority"]
        else:
            if priority not in PRIORITIES:
                raise ComplaintServiceError("Priority must be Low, Normal, High, or auto.")
            stored_priority = priority

        complaint = create_complaint(
            session,
            user_id=user_id,
            detection_id=detection_id,
            session_id=detection.get("session_id"),
            title=title,
            description=description,
            road_name=road_name,
            city=city,
            state=state,
            latitude=detection.get("latitude"),
            longitude=detection.get("longitude"),
            location_source=detection.get("location_source") or "auto",
            address_details=serialize_address_details(detection.get("address_details")),
            severity=detection.get("severity"),
            confidence=detection.get("confidence"),
            evidence_path=evidence_path,
            source_type=detection.get("source_type"),
            priority=stored_priority,
            priority_score=priority_data["score"],
            priority_breakdown=serialize_breakdown(priority_data),
            reported_pothole_count=priority_data["reported_pothole_count"],
            similar_verified_reports=priority_data["similar_verified_reports"],
            duplicate_candidate_ids=json.dumps(
                collect_duplicate_candidate_ids(possible_duplicates)
            ),
        )
        session.add(
            AuditLog(
                admin_id=user_id,
                action="complaint.created",
                complaint_id=complaint.complaint_id,
                timestamp=datetime.utcnow(),
                details=json.dumps(
                    {
                        "actor_id": user_id,
                        "title": complaint.title,
                        "priority": stored_priority,
                        "priority_score": priority_data["score"],
                        "possible_duplicates": collect_duplicate_candidate_ids(
                            possible_duplicates
                        ),
                    }
                ),
            )
        )

        if annotated_image_bytes is not None:
            saved_path = save_complaint_evidence(annotated_image_bytes, complaint.complaint_id)
            complaint.evidence_path = saved_path
            if detection_record is not None:
                detection_record.annotated_image_reference = saved_path

        original_path = save_original_evidence(
            original_media_bytes,
            complaint.complaint_id,
            original_media_type,
        )
        if original_path:
            complaint.original_evidence_path = original_path

        notify_admins_new_complaint(session, complaint)
        notify_user_complaint_submitted(session, complaint)
        session.flush()
        result = complaint_to_dict(complaint)

    return result


def list_user_complaints(user_id: int, limit: int = 100) -> list[dict[str, Any]]:
    if limit < 1:
        raise ComplaintServiceError("limit must be positive")
    with database_session() as session:
        return [complaint_to_dict(item) for item in list_complaints_for_user(session, user_id, limit)]


def get_user_complaint_detail(user_id: int, complaint_id: str) -> dict[str, Any] | None:
    with database_session() as session:
        item = session.scalar(
            select(Complaint).where(
                Complaint.complaint_id == complaint_id,
                Complaint.user_id == user_id,
            )
        )
        return complaint_to_dict(item) if item else None
