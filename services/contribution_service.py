"""Citizen contribution points and badges from verified complaint outcomes."""

from __future__ import annotations

import json
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.notifications import create_notification
from database.connection import database_session
from database.models import Complaint, Notification, User

VERIFIED_POINTS = 10
RESOLVED_BONUS_POINTS = 20
VERIFIED_STATUSES = ("Verified", "In Progress", "Resolved")
ROAD_SAFETY_BADGE = "Road Safety Contributor"
ACTIVE_REPORTER_BADGE = "Active Reporter"
ACTIVE_REPORTER_MIN = 3


class ContributionServiceError(ValueError):
    """Raised when contribution inputs are invalid."""


def parse_badges(raw: str | None) -> list[str]:
    if not raw:
        return []
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return []
    return [str(item) for item in value] if isinstance(value, list) else []


def _serialize_badges(badges: list[str]) -> str:
    return json.dumps(sorted(set(badges)))


def _event_exists(
    session: Session, user_id: int, complaint_id: str, event_key: str
) -> bool:
    return session.scalar(
        select(Notification.notification_id).where(
            Notification.recipient_user_id == user_id,
            Notification.complaint_id == complaint_id,
            Notification.event_key == event_key,
        )
    ) is not None


def _award(
    session: Session,
    complaint: Complaint,
    *,
    points: int,
    badge: str | None,
    event_key: str,
    title: str,
    message: str,
) -> dict[str, Any] | None:
    user = session.get(User, complaint.user_id)
    if user is None:
        return None
    if _event_exists(session, user.id, complaint.complaint_id, event_key):
        return None

    badges = parse_badges(user.badges)
    if badge:
        badges.append(badge)
    serialized_badges = _serialize_badges(badges)

    create_notification(
        session=session,
        recipient_user_id=user.id,
        complaint_id=complaint.complaint_id,
        title=title,
        message=message,
        notification_type="contribution",
        event_key=event_key,
        contribution_points=points,
        badges=serialized_badges,
    )
    user.contribution_points = int(user.contribution_points or 0) + points
    user.badges = serialized_badges
    complaint.contribution_points = int(complaint.contribution_points or 0) + points
    complaint.badges = serialized_badges
    session.flush()
    return {
        "user_id": user.id,
        "complaint_id": complaint.complaint_id,
        "points": points,
        "badges": parse_badges(serialized_badges),
        "total_points": user.contribution_points,
    }


def _verified_report_count(session: Session, user_id: int) -> int:
    return int(
        session.scalar(
            select(func.count())
            .select_from(Complaint)
            .where(
                Complaint.user_id == user_id,
                Complaint.status.in_(VERIFIED_STATUSES),
                Complaint.rejection_reason.is_(None),
            )
        )
        or 0
    )


def award_verification_points(
    session: Session, complaint: Complaint, actor_id: int
) -> dict[str, Any] | None:
    """Award points only when an administrator verifies a valid report."""
    if complaint.status != "Verified" or complaint.rejection_reason:
        return None
    count = _verified_report_count(session, complaint.user_id)
    badge = ROAD_SAFETY_BADGE if count >= 1 else None
    if count >= ACTIVE_REPORTER_MIN:
        badge = ACTIVE_REPORTER_BADGE
    return _award(
        session,
        complaint,
        points=VERIFIED_POINTS,
        badge=badge,
        event_key=f"contribution:verified:{complaint.complaint_id}",
        title="Verified report contribution",
        message=(
            f"Complaint {complaint.complaint_id} was verified by admin {actor_id}. "
            f"You earned {VERIFIED_POINTS} contribution points."
        ),
    )


def award_resolution_bonus(
    session: Session, complaint: Complaint, actor_id: int
) -> dict[str, Any] | None:
    """Award an extra bonus only when a valid complaint reaches Resolved."""
    if complaint.status != "Resolved" or complaint.rejection_reason:
        return None
    return _award(
        session,
        complaint,
        points=RESOLVED_BONUS_POINTS,
        badge=None,
        event_key=f"contribution:resolved:{complaint.complaint_id}",
        title="Resolved report bonus",
        message=(
            f"Complaint {complaint.complaint_id} was resolved by admin {actor_id}. "
            f"You earned an additional {RESOLVED_BONUS_POINTS} contribution points."
        ),
    )


def get_contribution_summary(user_id: int) -> dict[str, Any]:
    with database_session() as session:
        user = session.get(User, user_id)
        if user is None:
            raise ContributionServiceError("User not found.")
        records = session.scalars(
            select(Notification)
            .where(
                Notification.recipient_user_id == user_id,
                Notification.contribution_points > 0,
            )
            .order_by(Notification.created_at.desc())
        ).all()
        history = [
            {
                "notification_id": item.notification_id,
                "complaint_id": item.complaint_id,
                "title": item.title,
                "message": item.message,
                "points": item.contribution_points,
                "badges": parse_badges(item.badges),
                "created_at": (
                    item.created_at.isoformat() if item.created_at else None
                ),
            }
            for item in records
        ]
        return {
            "total_points": int(user.contribution_points or 0),
            "badges": parse_badges(user.badges),
            "verified_reports": _verified_report_count(session, user_id),
            "history": history,
        }
