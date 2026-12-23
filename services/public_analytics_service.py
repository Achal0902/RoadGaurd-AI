"""Aggregate-only road safety analytics safe for public display."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Any

from sqlalchemy import func, select

from database.connection import database_session
from database.models import Complaint

VERIFIED_STATUSES = ("Verified", "In Progress", "Resolved")
PENDING_STATUSES = ("Pending Review", "Under Review")


def get_public_analytics() -> dict[str, Any]:
    with database_session() as session:
        complaints = session.scalars(select(Complaint)).all()
        total_complaints = len(complaints)
        total_potholes = sum(
            int(item.reported_pothole_count or 1) for item in complaints
        )
        verified = sum(1 for item in complaints if item.status in VERIFIED_STATUSES)
        resolved = sum(1 for item in complaints if item.status == "Resolved")
        pending = sum(1 for item in complaints if item.status in PENDING_STATUSES)
        rejected = sum(1 for item in complaints if item.status == "Rejected")

        high_priority_areas: dict[str, int] = defaultdict(int)
        for item in complaints:
            if item.priority == "High":
                area = (item.city or item.road_name or "Unknown area").strip()
                high_priority_areas[area] += 1

        monthly: dict[str, int] = defaultdict(int)
        for item in complaints:
            created = item.created_at or datetime.utcnow()
            monthly[created.strftime("%Y-%m")] += 1

        return {
            "total_complaints": total_complaints,
            "total_potholes_reported": total_potholes,
            "verified_complaints": verified,
            "resolved_complaints": resolved,
            "pending_complaints": pending,
            "rejected_complaints": rejected,
            "high_priority_areas": dict(
                sorted(high_priority_areas.items(), key=lambda value: (-value[1], value[0]))
            ),
            "monthly_trends": dict(sorted(monthly.items())),
        }
