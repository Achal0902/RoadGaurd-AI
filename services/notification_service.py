"""Recipient-scoped notification queries and actions for the Streamlit UI."""

from __future__ import annotations

from typing import Any, Mapping

from app.notifications import (
    get_unread_count,
    get_unread_count_by_type,
    list_notifications,
    mark_all_as_read,
    mark_as_read,
)
from database.connection import database_session


class NotificationServiceError(ValueError):
    """Raised when notification input is invalid."""


def notification_to_dict(notification) -> dict[str, Any]:
    return {
        "notification_id": notification.notification_id,
        "recipient_user_id": notification.recipient_user_id,
        "complaint_id": notification.complaint_id,
        "title": notification.title,
        "message": notification.message,
        "notification_type": notification.notification_type,
        "event_key": notification.event_key,
        "complaint_title": notification.complaint_title,
        "severity": notification.severity,
        "priority": notification.priority,
        "location": notification.location,
        "submitted_at": (
            notification.submitted_at.isoformat() if notification.submitted_at else None
        ),
        "is_read": bool(notification.is_read),
        "created_at": notification.created_at.isoformat() if notification.created_at else None,
        "read_at": notification.read_at.isoformat() if notification.read_at else None,
    }


def get_notifications(
    user_id: int,
    *,
    scope: str = "all",
    notification_type: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    if scope not in ("all", "unread", "read"):
        raise NotificationServiceError("scope must be all, unread, or read")
    if limit < 1:
        raise NotificationServiceError("limit must be positive")
    with database_session() as session:
        records = list_notifications(
            session,
            user_id,
            only_unread=scope == "unread",
            only_read=scope == "read",
            notification_type=notification_type,
        )
        return [notification_to_dict(item) for item in records[:limit]]


def unread_count(user_id: int) -> int:
    with database_session() as session:
        return get_unread_count(session, user_id)


def new_complaint_count(actor: Mapping[str, Any] | None) -> int:
    if not actor or actor.get("role") != "ADMIN":
        return 0
    with database_session() as session:
        return get_unread_count_by_type(session, int(actor["id"]), "new_complaint")


def admin_new_complaint_feed(actor: Mapping[str, Any] | None, limit: int = 20) -> list[dict[str, Any]]:
    if not actor or actor.get("role") != "ADMIN":
        raise PermissionError("Administrator access is required.")
    return get_notifications(
        int(actor["id"]),
        scope="unread",
        notification_type="new_complaint",
        limit=limit,
    )


def mark_notification_read(user_id: int, notification_id: int) -> bool:
    with database_session() as session:
        return mark_as_read(session, notification_id, user_id)


def mark_all_read(user_id: int) -> int:
    with database_session() as session:
        return mark_all_as_read(session, user_id)
