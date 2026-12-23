"""Admin-only complaint workflow, analytics, and audit logging."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timedelta
from typing import Any, Mapping

from sqlalchemy import select

from database.complaint_repository import get_complaint_detail, search_complaints
from database.connection import database_session
from database.models import AuditLog, Complaint
from services.complaint_evidence import save_repair_evidence


STATUSES = (
    "Pending Review",
    "Under Review",
    "Verified",
    "In Progress",
    "Resolved",
    "Rejected",
)

ALLOWED_TRANSITIONS = {
    "Pending Review": ("Under Review", "Rejected"),
    "Under Review": ("Verified", "Rejected"),
    "Verified": ("In Progress",),
    "In Progress": ("Resolved",),
    "Resolved": (),
    "Rejected": (),
}

ACTION_TARGETS = {
    "review": "Under Review",
    "verify": "Verified",
    "start_progress": "In Progress",
    "resolve": "Resolved",
    "reject": "Rejected",
}


class AdminComplaintError(ValueError):
    """Raised when an admin workflow action is invalid."""


class AdminAuthorizationError(PermissionError):
    """Raised when a non-admin attempts an admin action."""


def _require_admin(actor: Mapping[str, Any] | None) -> dict[str, Any]:
    if not actor or actor.get("role") != "ADMIN":
        raise AdminAuthorizationError("Administrator access is required.")
    return dict(actor)


def _audit(
    session,
    admin: Mapping[str, Any],
    action: str,
    complaint_id: str | None,
    details: dict[str, Any],
) -> None:
    session.add(
        AuditLog(
            admin_id=int(admin["id"]),
            action=action,
            complaint_id=complaint_id,
            timestamp=datetime.utcnow(),
            details=json.dumps(details, ensure_ascii=False),
        )
    )


def get_admin_overview() -> dict[str, int]:
    with database_session() as session:
        complaints = session.scalars(select(Complaint)).all()
    counts = Counter(item.status for item in complaints)
    cutoff = datetime.utcnow() - timedelta(hours=24)
    return {
        "total": len(complaints),
        "new": sum(1 for item in complaints if item.created_at and item.created_at >= cutoff),
        "pending_review": counts.get("Pending Review", 0),
        "under_review": counts.get("Under Review", 0),
        "verified": counts.get("Verified", 0),
        "in_progress": counts.get("In Progress", 0),
        "resolved": counts.get("Resolved", 0),
        "rejected": counts.get("Rejected", 0),
    }


def search_admin_complaints(
    *,
    status: str | None = None,
    severity: str | None = None,
    priority: str | None = None,
    city: str | None = None,
    submitted_from=None,
    submitted_to=None,
    complaint_id: str | None = None,
) -> list[dict[str, Any]]:
    with database_session() as session:
        return search_complaints(
            session,
            status=status,
            severity=severity,
            priority=priority,
            city=city,
            submitted_from=submitted_from,
            submitted_to=submitted_to,
            complaint_id=complaint_id,
        )


def get_admin_complaint_detail(complaint_id: str) -> dict[str, Any] | None:
    with database_session() as session:
        return get_complaint_detail(session, complaint_id)


def get_admin_statistics() -> dict[str, dict[str, int]]:
    with database_session() as session:
        complaints = session.scalars(select(Complaint)).all()
    severity = Counter(item.severity or "Unknown" for item in complaints)
    status = Counter(item.status for item in complaints)
    city = Counter(item.city or "Unspecified" for item in complaints)
    monthly = Counter(
        item.created_at.strftime("%Y-%m") for item in complaints if item.created_at
    )
    pending = sum(
        1
        for item in complaints
        if item.status not in ("Resolved", "Rejected")
    )
    return {
        "severity": dict(severity),
        "status": dict(status),
        "city": dict(city),
        "monthly": dict(sorted(monthly.items())),
        "resolved_vs_pending": {
            "Resolved": status.get("Resolved", 0),
            "Pending": pending,
        },
    }


def perform_admin_action(
    *,
    actor: Mapping[str, Any] | None,
    complaint_id: str,
    action: str,
    reason: str | None = None,
    internal_remarks: str | None = None,
    public_status_update: str | None = None,
    repair_image_bytes: bytes | None = None,
) -> dict[str, Any]:
    admin = _require_admin(actor)
    if action not in ACTION_TARGETS and action != "update":
        raise AdminComplaintError("Unknown admin action.")
    if action == "reject" and not str(reason or "").strip():
        raise AdminComplaintError("A rejection reason is required.")
    if action == "update" and not any(
        [str(internal_remarks or "").strip(), str(public_status_update or "").strip(), repair_image_bytes]
    ):
        raise AdminComplaintError("Provide remarks, a public update, or repair evidence.")

    from app.notifications import notify_user_public_update, notify_user_status_change
    from services.contribution_service import (
        award_resolution_bonus,
        award_verification_points,
    )

    with database_session() as session:
        complaint = session.get(Complaint, complaint_id)
        if complaint is None:
            raise AdminComplaintError("Complaint not found.")

        old_status = complaint.status
        target_status = ACTION_TARGETS.get(action)
        if target_status and target_status not in ALLOWED_TRANSITIONS.get(old_status, ()):
            raise AdminComplaintError(
                f"Cannot change status from {old_status} to {target_status}."
            )

        now = datetime.utcnow()
        if internal_remarks and str(internal_remarks).strip():
            complaint.internal_remarks = str(internal_remarks).strip()
        if public_status_update and str(public_status_update).strip():
            complaint.public_status_update = str(public_status_update).strip()
        if repair_image_bytes is not None:
            complaint.after_repair_image_path = save_repair_evidence(
                repair_image_bytes, complaint.complaint_id
            )
            complaint.repair_completed_at = now
            if internal_remarks and str(internal_remarks).strip():
                complaint.repair_remarks = str(internal_remarks).strip()

        if action == "reject":
            complaint.rejection_reason = str(reason).strip()
            complaint.reviewed_by = int(admin["id"])
            complaint.reviewed_at = now

        contribution_result = None
        if target_status:
            complaint.status = target_status
            if action in ("review", "verify"):
                complaint.reviewed_by = int(admin["id"])
                complaint.reviewed_at = now
            complaint.updated_at = now
            notify_user_status_change(session, complaint, old_status)
            if action == "verify":
                contribution_result = award_verification_points(
                    session, complaint, int(admin["id"])
                )
            elif action == "resolve":
                contribution_result = award_resolution_bonus(
                    session, complaint, int(admin["id"])
                )
        elif public_status_update and str(public_status_update).strip():
            notify_user_public_update(session, complaint, str(public_status_update).strip())

        _audit(
            session,
            admin,
            f"complaint.{action}",
            complaint.complaint_id,
            {
                "actor_id": admin["id"],
                "actor_email": admin.get("email"),
                "actor_name": admin.get("full_name"),
                "old_status": old_status,
                "new_status": complaint.status,
                "reason": str(reason or "").strip() or None,
                "internal_remarks": str(internal_remarks or "").strip() or None,
                "public_status_update": str(public_status_update or "").strip() or None,
                "repair_evidence": bool(repair_image_bytes),
                "repair_evidence_path": complaint.after_repair_image_path,
                "contribution_points": (
                    contribution_result.get("points") if contribution_result else None
                ),
                "contribution_badges": (
                    contribution_result.get("badges") if contribution_result else []
                ),
            },
        )
        session.flush()
        result = get_complaint_detail(session, complaint.complaint_id)
    return result or {}


def create_admin_with_audit(
    actor: Mapping[str, Any] | None,
    *,
    full_name: str,
    email: str,
    mobile: str,
    password: str,
    address: str | None = None,
) -> Any:
    admin = _require_admin(actor)
    from app.auth import create_admin_user

    created = create_admin_user(admin, full_name, email, mobile, password, address)
    with database_session() as session:
        _audit(
            session,
            admin,
            "admin.created",
            None,
            {
                "actor_id": admin["id"],
                "actor_email": admin.get("email"),
                "created_admin_email": created.email,
                "created_admin_name": created.full_name,
            },
        )
    return created
