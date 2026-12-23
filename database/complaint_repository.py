"""Persistence helpers for user complaints linked to AI detections."""

from __future__ import annotations

import json
from datetime import date, datetime, time
from typing import Any
from uuid import uuid4

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from database.models import Complaint, PotholeDetection, User
from services.geocoding import deserialize_address_details

COMPLAINT_STATUS_PENDING = "Pending Review"
PRIORITIES = ("Low", "Normal", "High")


class ComplaintValidationError(ValueError):
    """Raised when complaint data cannot be persisted safely."""


def _clean(value: str | None, field: str, max_length: int, required: bool = False) -> str | None:
    if value is None:
        if required:
            raise ComplaintValidationError(f"{field} is required.")
        return None
    cleaned = value.strip()
    if not cleaned:
        if required:
            raise ComplaintValidationError(f"{field} is required.")
        return None
    if len(cleaned) > max_length:
        raise ComplaintValidationError(f"{field} must be {max_length} characters or fewer.")
    return cleaned


def existing_complaint_for_detection(
    session: Session,
    user_id: int,
    detection_id: str,
) -> Complaint | None:
    return session.scalar(
        select(Complaint).where(
            Complaint.user_id == user_id,
            Complaint.detection_id == detection_id,
        )
    )


def create_complaint(
    session: Session,
    *,
    user_id: int,
    detection_id: str,
    session_id: str | None,
    title: str,
    description: str,
    road_name: str | None,
    city: str | None,
    state: str | None,
    latitude: float | None,
    longitude: float | None,
    location_source: str,
    severity: str,
    confidence: float | None,
    evidence_path: str | None,
    source_type: str | None,
    priority: str,
    priority_score: int | None = None,
    priority_breakdown: str | None = None,
    reported_pothole_count: int = 1,
    similar_verified_reports: int = 0,
    duplicate_candidate_ids: str | None = None,
    source_report_id: str | None = None,
    supporting_report_ids: str | None = None,
    address_details: str | None = None,
) -> Complaint:
    if user_id <= 0:
        raise ComplaintValidationError("A valid user is required.")
    if not detection_id:
        raise ComplaintValidationError("A detection is required to file a complaint.")
    if priority not in PRIORITIES:
        raise ComplaintValidationError("Priority must be Low, Normal, or High.")

    complaint = Complaint(
        complaint_id=str(uuid4()),
        user_id=user_id,
        detection_id=detection_id,
        session_id=session_id,
        title=_clean(title, "Title", 255, required=True),
        description=_clean(description, "Description", 5000, required=True),
        road_name=_clean(road_name, "Road", 255),
        city=_clean(city, "City", 100),
        state=_clean(state, "State", 100),
        latitude=latitude,
        longitude=longitude,
        location_source=location_source or "auto",
        address_details=address_details,
        severity=severity,
        confidence=confidence,
        evidence_path=evidence_path,
        source_type=source_type,
        status=COMPLAINT_STATUS_PENDING,
        priority=priority,
        priority_score=priority_score,
        priority_breakdown=priority_breakdown,
        reported_pothole_count=reported_pothole_count,
        similar_verified_reports=similar_verified_reports,
        duplicate_candidate_ids=duplicate_candidate_ids or "[]",
        source_report_id=source_report_id,
        supporting_report_ids=supporting_report_ids or "[]",
        contribution_points=0,
        badges="[]",
        created_at=datetime.utcnow(),
        updated_at=datetime.utcnow(),
    )
    session.add(complaint)

    detection = session.get(PotholeDetection, detection_id)
    if detection is not None and evidence_path:
        detection.annotated_image_reference = evidence_path

    session.flush()
    return complaint


def list_complaints_for_user(session: Session, user_id: int, limit: int = 100) -> list[Complaint]:
    if limit < 1:
        raise ComplaintValidationError("limit must be positive")
    return list(
        session.scalars(
            select(Complaint)
            .where(Complaint.user_id == user_id)
            .order_by(Complaint.created_at.desc())
            .limit(limit)
        ).all()
    )


def search_complaints(
    session: Session,
    *,
    status: str | None = None,
    severity: str | None = None,
    priority: str | None = None,
    city: str | None = None,
    submitted_from: date | None = None,
    submitted_to: date | None = None,
    complaint_id: str | None = None,
    limit: int = 500,
) -> list[dict[str, Any]]:
    if limit < 1:
        raise ComplaintValidationError("limit must be positive")
    statement = select(Complaint, User.full_name).join(User, User.id == Complaint.user_id)
    if status and status != "All":
        statement = statement.where(Complaint.status == status)
    if severity and severity != "All":
        statement = statement.where(Complaint.severity == severity)
    if priority and priority != "All":
        statement = statement.where(Complaint.priority == priority)
    if city and city.strip():
        statement = statement.where(
            func.lower(func.coalesce(Complaint.city, "")).contains(city.strip().lower())
        )
    if complaint_id and complaint_id.strip():
        statement = statement.where(
            Complaint.complaint_id.contains(complaint_id.strip())
        )
    if submitted_from is not None:
        statement = statement.where(
            Complaint.created_at >= datetime.combine(submitted_from, time.min)
        )
    if submitted_to is not None:
        statement = statement.where(
            Complaint.created_at <= datetime.combine(submitted_to, time.max)
        )
    statement = statement.order_by(Complaint.created_at.desc()).limit(limit)
    rows = session.execute(statement).all()
    results = []
    for complaint, user_name in rows:
        item = complaint_to_dict(complaint)
        item["user_name"] = user_name
        results.append(item)
    return results


def get_complaint_detail(session: Session, complaint_id: str) -> dict[str, Any] | None:
    row = session.execute(
        select(
            Complaint,
            User.full_name,
            User.email,
            User.mobile,
            User.address,
        ).join(User, User.id == Complaint.user_id).where(
            Complaint.complaint_id == complaint_id
        )
    ).first()
    if row is None:
        return None
    complaint, user_name, email, mobile, address = row
    result = complaint_to_dict(complaint)
    result.update(
        {
            "user_name": user_name,
            "user_email": email,
            "user_mobile": mobile,
            "user_address": address,
        }
    )
    detection = (
        session.get(PotholeDetection, complaint.detection_id)
        if complaint.detection_id
        else None
    )
    if detection is not None:
        result.update(
            {
                "detection_id": detection.detection_id,
                "detection_session_id": detection.session_id,
                "detection_timestamp": (
                    detection.timestamp.isoformat() if detection.timestamp else None
                ),
                "detection_source_type": detection.source_type,
                "detection_severity": detection.severity,
                "detection_confidence": detection.confidence,
                "detection_road_condition": detection.road_condition,
                "detection_risk_level": detection.risk_level,
                "detection_latitude": detection.latitude,
                "detection_longitude": detection.longitude,
                "detection_location_source": detection.location_source,
                "detection_gps_accuracy_m": detection.gps_accuracy_m,
                "detection_original_reference": detection.original_image_reference,
                "detection_annotated_reference": detection.annotated_image_reference,
            }
        )
    return result


def complaint_to_dict(complaint: Complaint) -> dict[str, Any]:
    return {
        "complaint_id": complaint.complaint_id,
        "user_id": complaint.user_id,
        "detection_id": complaint.detection_id,
        "session_id": complaint.session_id,
        "title": complaint.title,
        "description": complaint.description,
        "road_name": complaint.road_name,
        "city": complaint.city,
        "state": complaint.state,
        "latitude": complaint.latitude,
        "longitude": complaint.longitude,
        "location_source": complaint.location_source,
        "address_details": deserialize_address_details(complaint.address_details),
        "severity": complaint.severity,
        "confidence": complaint.confidence,
        "evidence_path": complaint.evidence_path,
        "original_evidence_path": complaint.original_evidence_path,
        "source_type": complaint.source_type,
        "status": complaint.status,
        "reviewed_by": complaint.reviewed_by,
        "reviewed_at": complaint.reviewed_at.isoformat() if complaint.reviewed_at else None,
        "rejection_reason": complaint.rejection_reason,
        "internal_remarks": complaint.internal_remarks,
        "public_status_update": complaint.public_status_update,
        "after_repair_image_path": complaint.after_repair_image_path,
        "repair_completed_at": (
            complaint.repair_completed_at.isoformat()
            if complaint.repair_completed_at
            else None
        ),
        "repair_remarks": complaint.repair_remarks,
        "priority": complaint.priority,
        "priority_score": complaint.priority_score,
        "priority_breakdown": complaint.priority_breakdown,
        "reported_pothole_count": complaint.reported_pothole_count,
        "similar_verified_reports": complaint.similar_verified_reports,
        "duplicate_candidate_ids": complaint.duplicate_candidate_ids,
        "source_report_id": complaint.source_report_id,
        "supporting_report_ids": complaint.supporting_report_ids,
        "contribution_points": complaint.contribution_points,
        "badges": complaint.badges,
        "created_at": complaint.created_at.isoformat() if complaint.created_at else None,
        "updated_at": complaint.updated_at.isoformat() if complaint.updated_at else None,
    }


def get_complaint_for_report(
    session: Session, canonical_report_id: str
) -> dict[str, Any] | None:
    complaint = session.scalar(
        select(Complaint).where(Complaint.source_report_id == canonical_report_id)
    )
    return complaint_to_dict(complaint) if complaint else None


def link_supporting_reports(
    session: Session, canonical_report_id: str, report_ids: list[str]
) -> dict[str, Any] | None:
    complaint = session.scalar(
        select(Complaint).where(Complaint.source_report_id == canonical_report_id)
    )
    if complaint is None:
        return None
    try:
        existing = json.loads(complaint.supporting_report_ids or "[]")
    except (TypeError, ValueError):
        existing = []
    if not isinstance(existing, list):
        existing = []
    known = {str(item) for item in existing}
    for report_id in report_ids:
        if report_id and report_id not in known:
            existing.append(report_id)
            known.add(report_id)
    complaint.supporting_report_ids = json.dumps(existing, separators=(",", ":"))
    complaint.updated_at = datetime.utcnow()
    session.flush()
    return complaint_to_dict(complaint)
