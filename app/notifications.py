"""Persistent in-app notifications with optional e-mail delivery."""

from __future__ import annotations

import hashlib
from datetime import datetime
from typing import List, Optional

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from database.models import Complaint, Notification, User
from .email import send_email


def _event_condition(notification_type: str, event_key: str | None):
    if event_key:
        return Notification.event_key == event_key
    return Notification.notification_type == notification_type


def _existing_notification(
    session: Session,
    recipient_user_id: int,
    complaint_id: Optional[str],
    notification_type: str,
    event_key: str | None,
) -> Notification | None:
    return session.scalar(
        select(Notification)
        .where(
            Notification.recipient_user_id == recipient_user_id,
            Notification.complaint_id == complaint_id,
            _event_condition(notification_type, event_key),
        )
        .limit(1)
    )


def create_notification(
    session: Session,
    recipient_user_id: int,
    complaint_id: Optional[str],
    title: str,
    message: str,
    notification_type: str,
    send_email_flag: bool = True,
    *,
    event_key: str | None = None,
    complaint_title: str | None = None,
    severity: str | None = None,
    priority: str | None = None,
    location: str | None = None,
    submitted_at: datetime | None = None,
    contribution_points: int = 0,
    badges: str | None = None,
) -> Notification:
    existing = _existing_notification(
        session,
        recipient_user_id,
        complaint_id,
        notification_type,
        event_key,
    )
    if existing is not None:
        return existing

    notification = Notification(
        recipient_user_id=recipient_user_id,
        complaint_id=complaint_id,
        title=title,
        message=message,
        notification_type=notification_type,
        event_key=event_key,
        complaint_title=complaint_title,
        severity=severity,
        priority=priority,
        location=location,
        submitted_at=submitted_at,
        contribution_points=contribution_points,
        badges=badges or "[]",
        is_read=False,
        created_at=datetime.utcnow(),
    )
    session.add(notification)
    session.flush()

    if send_email_flag:
        try:
            user = session.get(User, recipient_user_id)
            if user and getattr(user, "email", None):
                send_email(
                    to=user.email,
                    subject=f"[RoadGuard AI] {title}",
                    body=f"{message}\n\nComplaint ID: {complaint_id or 'N/A'}",
                )
        except Exception as exc:
            print(f"[notifications] email send failed: {exc}")
    return notification


def get_unread_count(session: Session, user_id: int) -> int:
    stmt = (
        select(Notification.notification_id)
        .where(
            Notification.recipient_user_id == user_id,
            Notification.is_read.is_(False),
        )
    )
    return session.execute(select(func.count()).select_from(stmt.subquery())).scalar_one()


def get_unread_count_by_type(session: Session, user_id: int, notification_type: str) -> int:
    stmt = (
        select(Notification.notification_id)
        .where(
            Notification.recipient_user_id == user_id,
            Notification.notification_type == notification_type,
            Notification.is_read.is_(False),
        )
    )
    return session.execute(select(func.count()).select_from(stmt.subquery())).scalar_one()


def list_notifications(
    session: Session,
    user_id: int,
    only_unread: bool = False,
    only_read: bool = False,
    notification_type: str | None = None,
) -> List[Notification]:
    stmt = select(Notification).where(Notification.recipient_user_id == user_id)
    if only_unread:
        stmt = stmt.where(Notification.is_read.is_(False))
    if only_read:
        stmt = stmt.where(Notification.is_read.is_(True))
    if notification_type:
        stmt = stmt.where(Notification.notification_type == notification_type)
    stmt = stmt.order_by(Notification.created_at.desc())
    return list(session.execute(stmt).scalars().all())


def mark_as_read(session: Session, notification_id: int, recipient_user_id: int) -> bool:
    result = session.execute(
        update(Notification)
        .where(
            Notification.notification_id == notification_id,
            Notification.recipient_user_id == recipient_user_id,
            Notification.is_read.is_(False),
        )
        .values(is_read=True, read_at=datetime.utcnow())
    )
    return result.rowcount > 0


def mark_all_as_read(session: Session, user_id: int) -> int:
    result = session.execute(
        update(Notification)
        .where(
            Notification.recipient_user_id == user_id,
            Notification.is_read.is_(False),
        )
        .values(is_read=True, read_at=datetime.utcnow())
    )
    return result.rowcount


def _complaint_location(complaint: Complaint) -> str:
    parts = [complaint.city, complaint.state, complaint.road_name]
    return ", ".join(part for part in parts if part) or "Location unavailable"


def _complaint_metadata(complaint: Complaint) -> dict:
    return {
        "complaint_title": complaint.title,
        "severity": complaint.severity,
        "priority": complaint.priority,
        "location": _complaint_location(complaint),
        "submitted_at": complaint.created_at,
    }


def notify_admins_new_complaint(session: Session, complaint: Complaint) -> None:
    admins = session.scalars(select(User).where(User.role == "ADMIN")).all()
    message = (
        f"New complaint: {complaint.complaint_id}\n"
        f"Title: {complaint.title}\n"
        f"Severity: {complaint.severity or 'N/A'} | Priority: {complaint.priority}\n"
        f"Location: {_complaint_location(complaint)}\n"
        f"Submitted: {complaint.created_at.isoformat()}"
    )
    for admin in admins:
        create_notification(
            session=session,
            recipient_user_id=admin.id,
            complaint_id=complaint.complaint_id,
            title="New pothole complaint submitted",
            message=message,
            notification_type="new_complaint",
            event_key=f"new_complaint:{complaint.complaint_id}",
            **_complaint_metadata(complaint),
        )


def notify_user_complaint_submitted(session: Session, complaint: Complaint) -> None:
    create_notification(
        session=session,
        recipient_user_id=complaint.user_id,
        complaint_id=complaint.complaint_id,
        title="Complaint submitted successfully",
        message=(
            f"Your complaint has been submitted for review.\n"
            f"ID: {complaint.complaint_id}\n"
            f"Title: {complaint.title}\n"
            f"Submitted: {complaint.created_at.isoformat()}"
        ),
        notification_type="complaint_submitted",
        event_key=f"complaint_submitted:{complaint.complaint_id}",
        **_complaint_metadata(complaint),
    )


def notify_user_status_change(session: Session, complaint: Complaint, old_status: str) -> None:
    new_status = complaint.status
    title = f"Complaint {complaint.complaint_id} status update"
    message = f"Your complaint \"{complaint.title}\" is now **{new_status}**."
    if new_status.lower() == "rejected":
        reason = getattr(complaint, "rejection_reason", None)
        if reason:
            message += f"\nReason: {reason}"
    message += f"\nSubmitted: {complaint.created_at.isoformat()}"
    notification_type = f"status_change_{new_status.lower().replace(' ', '_')}"
    create_notification(
        session=session,
        recipient_user_id=complaint.user_id,
        complaint_id=complaint.complaint_id,
        title=title,
        message=message,
        notification_type=notification_type,
        event_key=f"status_change:{complaint.complaint_id}:{new_status}",
        **_complaint_metadata(complaint),
    )


def notify_user_public_update(session: Session, complaint: Complaint, update_text: str) -> None:
    digest = hashlib.sha256(update_text.encode("utf-8")).hexdigest()[:12]
    create_notification(
        session=session,
        recipient_user_id=complaint.user_id,
        complaint_id=complaint.complaint_id,
        title="Complaint status update",
        message=f"Complaint {complaint.complaint_id}: {update_text}\nStatus: {complaint.status}",
        notification_type="status_update",
        event_key=f"public_update:{complaint.complaint_id}:{digest}",
        **_complaint_metadata(complaint),
    )
