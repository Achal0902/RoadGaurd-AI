"""Persistence operations for user-submitted pothole reports."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from math import isfinite
from typing import Any
from uuid import uuid4

from sqlalchemy import select

from database.complaint_repository import (
    get_complaint_for_report,
    link_supporting_reports,
)
from database.connection import database_session, initialize_database
from database.models import AuditLog, PotholeReport, User
from services.geocoding import deserialize_address_details, serialize_address_details
from services.duplicate_detection_service import (
    configured_report_radius_m,
    find_possible_report_duplicates,
)

REPORT_STATUSES = ("Pending", "Verified", "Resolved", "Rejected")
_merge_lock = threading.RLock()


class ReportNotFoundError(LookupError):
    """Raised when a requested public report does not exist."""


class ReportTransitionError(ValueError):
    """Raised when a report status transition is not allowed."""


class ReportMergeError(ValueError):
    """Raised when a duplicate report cannot be linked safely."""


def _report_to_dict(record: PotholeReport) -> dict[str, Any]:
    try:
        linked_count = len(record.duplicates)
    except Exception:
        linked_count = 0
    return {
        "report_id": record.report_id,
        "submitted_at": record.submitted_at.isoformat(),
        "severity": record.severity,
        "description": record.description,
        "latitude": record.latitude,
        "longitude": record.longitude,
        "gps_accuracy_m": record.gps_accuracy_m,
        "gps_timestamp": record.gps_timestamp.isoformat() if record.gps_timestamp else None,
        "location_source": record.location_source,
        "address_details": deserialize_address_details(record.address_details),
        "image_reference": record.image_reference,
        "duplicate_candidate_ids": json.loads(record.duplicate_candidate_ids),
        "status": record.status,
        "reviewed_at": record.reviewed_at.isoformat() if record.reviewed_at else None,
        "reviewed_by": record.reviewed_by,
        "user_id": record.user_id,
        "canonical_report_id": record.canonical_report_id,
        "is_duplicate": record.canonical_report_id is not None,
        "linked_report_count": linked_count,
        "merged_at": record.merged_at.isoformat() if record.merged_at else None,
        "merged_by": record.merged_by,
    }


def _validate_report_payload(report: dict[str, Any]) -> None:
    latitude = report.get("latitude")
    longitude = report.get("longitude")
    if (latitude is None) != (longitude is None):
        raise ValueError("Latitude and longitude must be provided together.")
    if latitude is not None and (
        not -90.0 <= float(latitude) <= 90.0
        or not -180.0 <= float(longitude) <= 180.0
    ):
        raise ValueError("Report coordinates are outside valid geographic ranges.")
    accuracy = report.get("gps_accuracy_m")
    if accuracy is not None:
        if not isfinite(float(accuracy)) or float(accuracy) < 0:
            raise ValueError("GPS accuracy must be a finite non-negative number.")
    severity = report.get("severity")
    if severity not in ("Minor", "Moderate", "Severe"):
        raise ValueError("Severity must be Minor, Moderate, or Severe.")
    description = str(report.get("description", "")).strip()
    if not description or len(description) > 2000:
        raise ValueError("Description must contain between 1 and 2000 characters.")


def _build_report_record(
    report: dict[str, Any], *, user_id: int | None = None
) -> PotholeReport:
    return PotholeReport(
        report_id=report.get("report_id") or str(uuid4()),
        submitted_at=report.get("submitted_at") or datetime.now(timezone.utc),
        severity=report["severity"],
        description=str(report["description"]).strip(),
        latitude=float(report["latitude"]) if report.get("latitude") is not None else None,
        longitude=float(report["longitude"]) if report.get("longitude") is not None else None,
        gps_accuracy_m=(
            float(report["gps_accuracy_m"])
            if report.get("gps_accuracy_m") is not None
            else None
        ),
        gps_timestamp=report.get("gps_timestamp"),
        location_source=report["location_source"],
        address_details=serialize_address_details(report.get("address_details")),
        image_reference=report.get("image_reference"),
        duplicate_candidate_ids=json.dumps(
            report.get("duplicate_candidate_ids", []), separators=(",", ":")
        ),
        status="Pending",
        user_id=user_id if user_id is not None else report.get("user_id"),
        canonical_report_id=report.get("canonical_report_id"),
        merged_at=report.get("merged_at"),
        merged_by=report.get("merged_by"),
    )


def create_report(report: dict[str, Any]) -> dict[str, Any]:
    """Persist one report without creating or changing an AI detection."""
    initialize_database()
    _validate_report_payload(report)
    record = _build_report_record(report)
    with database_session() as session:
        session.add(record)
        session.flush()
        session.refresh(record)
        return _report_to_dict(record)


def _resolve_root(session, report_id: str) -> PotholeReport:
    visited: set[str] = set()
    current_id = str(report_id)
    while True:
        if current_id in visited:
            raise ReportMergeError("Circular report duplicate relationship detected.")
        visited.add(current_id)
        record = session.get(PotholeReport, current_id)
        if record is None:
            raise ReportNotFoundError(f"Report {current_id} was not found.")
        if not record.canonical_report_id:
            return record
        current_id = record.canonical_report_id


def _collect_group(session, root: PotholeReport) -> list[PotholeReport]:
    collected: list[PotholeReport] = []
    seen: set[str] = set()
    pending = [root]
    while pending:
        current = pending.pop(0)
        if current.report_id in seen:
            continue
        seen.add(current.report_id)
        collected.append(current)
        children = session.scalars(
            select(PotholeReport).where(
                PotholeReport.canonical_report_id == current.report_id
            )
        ).all()
        pending.extend(children)
    collected.sort(
        key=lambda item: (
            item.submitted_at or datetime.max.replace(tzinfo=timezone.utc),
            item.report_id,
        )
    )
    return collected


def _audit_report_action(
    session,
    *,
    action: str,
    report_id: str,
    canonical_report_id: str,
    actor_user_id: int | None,
    reviewer: str,
) -> None:
    actor = session.get(User, actor_user_id) if actor_user_id is not None else None
    if actor is None:
        actor = session.scalar(select(User).where(User.role == "ADMIN").limit(1))
    if actor is None:
        return
    session.add(
        AuditLog(
            admin_id=actor.id,
            action=action,
            report_id=report_id,
            details=json.dumps(
                {
                    "report_id": report_id,
                    "canonical_report_id": canonical_report_id,
                    "reviewer": reviewer,
                },
                separators=(",", ":"),
            ),
            timestamp=datetime.utcnow(),
        )
    )


def _link_duplicate(
    session,
    *,
    duplicate: PotholeReport,
    canonical: PotholeReport,
    actor_user_id: int | None,
    reviewer: str,
) -> PotholeReport:
    if duplicate.report_id == canonical.report_id:
        raise ReportMergeError("A report cannot be linked to itself.")
    root = _resolve_root(session, canonical.report_id)
    if root.report_id == duplicate.report_id:
        raise ReportMergeError("A report cannot be linked to itself.")
    if duplicate.canonical_report_id:
        existing_root = _resolve_root(session, duplicate.canonical_report_id)
        if existing_root.report_id == root.report_id:
            return root
        raise ReportMergeError(
            "This report is already linked to a different canonical report."
        )
    duplicate.canonical_report_id = root.report_id
    duplicate.merged_at = datetime.now(timezone.utc)
    duplicate.merged_by = (reviewer or "system")[:100]
    try:
        candidate_ids = json.loads(duplicate.duplicate_candidate_ids or "[]")
    except (TypeError, ValueError):
        candidate_ids = []
    if not isinstance(candidate_ids, list):
        candidate_ids = []
    if root.report_id not in candidate_ids:
        candidate_ids.append(root.report_id)
    duplicate.duplicate_candidate_ids = json.dumps(
        candidate_ids, separators=(",", ":")
    )
    link_supporting_reports(session, root.report_id, [duplicate.report_id])
    _audit_report_action(
        session,
        action="report.merged",
        report_id=duplicate.report_id,
        canonical_report_id=root.report_id,
        actor_user_id=actor_user_id,
        reviewer=reviewer,
    )
    session.flush()
    return root


def create_report_with_merge(
    report: dict[str, Any], *, actor_user_id: int | None = None
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Create a report and atomically link it to the nearest valid canonical report."""
    with _merge_lock:
        initialize_database()
        _validate_report_payload(report)
        radius = report.get("duplicate_radius_m")
        if radius is None:
            radius = configured_report_radius_m()
        with database_session() as session:
            candidates = find_possible_report_duplicates(
                session,
                latitude=report.get("latitude"),
                longitude=report.get("longitude"),
                radius_m=float(radius),
            )
            roots: dict[str, PotholeReport] = {}
            for candidate in candidates:
                try:
                    root = _resolve_root(session, candidate["report_id"])
                except (ReportNotFoundError, ReportMergeError):
                    continue
                if root.status == "Rejected":
                    continue
                current = roots.get(root.report_id)
                if current is None or (
                    root.submitted_at or datetime.max.replace(tzinfo=timezone.utc)
                ) < (current.submitted_at or datetime.max.replace(tzinfo=timezone.utc)):
                    roots[root.report_id] = root
            canonical = roots.get(
                min(
                    roots,
                    key=lambda key: (
                        roots[key].submitted_at
                        or datetime.max.replace(tzinfo=timezone.utc),
                        key,
                    ),
                )
            ) if roots else None

            record = _build_report_record(report, user_id=actor_user_id)
            candidate_ids = [candidate["report_id"] for candidate in candidates]
            reviewer = (report.get("merged_by") or "system")[:100]
            if canonical is not None:
                record.canonical_report_id = canonical.report_id
                record.merged_at = datetime.now(timezone.utc)
                record.merged_by = reviewer
                if canonical.report_id not in candidate_ids:
                    candidate_ids.append(canonical.report_id)
            record.duplicate_candidate_ids = json.dumps(
                candidate_ids, separators=(",", ":")
            )
            session.add(record)
            session.flush()
            if canonical is not None:
                link_supporting_reports(session, canonical.report_id, [record.report_id])
                _audit_report_action(
                    session,
                    action="report.merged",
                    report_id=record.report_id,
                    canonical_report_id=canonical.report_id,
                    actor_user_id=actor_user_id,
                    reviewer=reviewer,
                )
            session.refresh(record)
            return _report_to_dict(record), candidates


def link_report_as_duplicate(
    duplicate_id: str,
    canonical_id: str,
    *,
    actor_user_id: int | None = None,
    reviewer: str = "authorized-reviewer",
) -> dict[str, Any]:
    """Explicitly link an existing report to a canonical report."""
    with _merge_lock:
        initialize_database()
        with database_session() as session:
            duplicate = session.get(PotholeReport, duplicate_id)
            canonical = session.get(PotholeReport, canonical_id)
            if duplicate is None:
                raise ReportNotFoundError(f"Report {duplicate_id} was not found.")
            if canonical is None:
                raise ReportNotFoundError(f"Report {canonical_id} was not found.")
            _link_duplicate(
                session,
                duplicate=duplicate,
                canonical=canonical,
                actor_user_id=actor_user_id,
                reviewer=reviewer,
            )
            session.refresh(duplicate)
            return _report_to_dict(duplicate)


def get_report_group(report_id: str) -> dict[str, Any] | None:
    """Return a canonical report with every linked submission and its complaint."""
    if not report_id:
        return None
    initialize_database()
    with database_session() as session:
        root = _resolve_root(session, report_id)
        submissions = [_report_to_dict(item) for item in _collect_group(session, root)]
        return {
            "canonical": _report_to_dict(root),
            "submissions": submissions,
            "linked_complaint": get_complaint_for_report(session, root.report_id),
        }


def list_reports(
    status: str | None = None, limit: int | None = None
) -> list[dict[str, Any]]:
    """Return reports newest first, optionally filtering by workflow status."""
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive.")
    if status is not None and status not in REPORT_STATUSES:
        raise ValueError(f"Unknown report status: {status}")
    initialize_database()
    statement = select(PotholeReport)
    if status:
        statement = statement.where(PotholeReport.status == status)
    statement = statement.order_by(PotholeReport.submitted_at.desc())
    if limit is not None:
        statement = statement.limit(limit)
    with database_session() as session:
        records = session.scalars(statement).all()
        return [_report_to_dict(record) for record in records]


def get_report(report_id: str) -> dict[str, Any] | None:
    """Retrieve a report by its ID."""
    if not report_id:
        return None
    initialize_database()
    with database_session() as session:
        record = session.get(PotholeReport, report_id)
        return _report_to_dict(record) if record else None


def update_report_status(
    report_id: str, new_status: str, reviewer: str
) -> dict[str, Any]:
    """Apply the supported review workflow to a report and its linked submissions."""
    if new_status not in REPORT_STATUSES:
        raise ReportTransitionError(f"Unknown report status: {new_status}")
    if not reviewer.strip():
        raise ValueError("Reviewer identity is required.")
    with _merge_lock:
        initialize_database()
        with database_session() as session:
            record = session.get(PotholeReport, report_id)
            if record is None:
                raise ReportNotFoundError(f"Report {report_id} was not found.")
            allowed = {
                "Pending": {"Verified", "Rejected"},
                "Verified": {"Resolved", "Rejected"},
            }
            if new_status not in allowed.get(record.status, set()):
                raise ReportTransitionError(
                    f"Cannot change report status from {record.status} to {new_status}."
                )
            root = _resolve_root(session, record.report_id)
            reviewed_at = datetime.now(timezone.utc)
            reviewed_by = reviewer.strip()[:100]
            for target in _collect_group(session, root):
                target.status = new_status
                target.reviewed_at = reviewed_at
                target.reviewed_by = reviewed_by
            session.flush()
            session.refresh(record)
            return _report_to_dict(record)
