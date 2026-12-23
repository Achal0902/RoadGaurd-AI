"""Complaint audit timeline helpers."""

from __future__ import annotations

from typing import Any

from sqlalchemy import select

from database.connection import database_session
from database.models import AuditLog, User


def get_complaint_audit_history(complaint_id: str) -> list[dict[str, Any]]:
    with database_session() as session:
        rows = session.execute(
            select(AuditLog, User.full_name)
            .join(User, User.id == AuditLog.admin_id)
            .where(AuditLog.complaint_id == complaint_id)
            .order_by(AuditLog.timestamp.asc(), AuditLog.log_id.asc())
        ).all()
        return [
            {
                "log_id": log.log_id,
                "actor_id": log.admin_id,
                "actor_name": name,
                "action": log.action,
                "timestamp": log.timestamp.isoformat(),
                "details": log.details,
            }
            for log, name in rows
        ]
