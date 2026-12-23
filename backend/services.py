"""Backend business logic shared by FastAPI routers."""

from __future__ import annotations

from datetime import datetime, timezone
from threading import Lock
from typing import Any

from database.repository import (
    filter_detection_history,
    get_detection,
    list_gps_detections,
    list_session_summaries,
)
from services.gps_validation import GpsLocation


_gps_lock = Lock()
_current_gps: GpsLocation | None = None
_current_gps_source = "Unavailable"


def set_current_gps(location: GpsLocation, source: str = "Browser GPS") -> dict[str, Any]:
    global _current_gps, _current_gps_source
    with _gps_lock:
        _current_gps = location
        _current_gps_source = source
    return gps_status()


def gps_status() -> dict[str, Any]:
    with _gps_lock:
        location = _current_gps
        source = _current_gps_source
    if location is None:
        return {
            "available": False,
            "latitude": None,
            "longitude": None,
            "accuracy_m": None,
            "timestamp": None,
            "location_source": "Unavailable",
            "address_details": None,
        }
    return {
        "available": True,
        "latitude": location.latitude,
        "longitude": location.longitude,
        "accuracy_m": location.accuracy_m,
        "timestamp": location.timestamp,
        "location_source": source,
        "address_details": (
            location.address.populated_fields() if location.address else None
        ),
    }


def detection_history(
    *,
    limit: int = 100,
    severity: str | None = None,
    source: str | None = None,
    session_id: str | None = None,
    gps_available: bool | None = None,
    detection_id: str | None = None,
) -> list[dict[str, Any]]:
    severities = [severity] if severity else None
    sources = [source] if source else None
    return filter_detection_history(
        severities=severities,
        source_types=sources,
        session_id=session_id,
        gps_available=gps_available,
        detection_id=detection_id,
        limit=limit,
    )


def get_detection_by_id(detection_id: str) -> dict[str, Any] | None:
    return get_detection(detection_id)


def map_potholes() -> list[dict[str, Any]]:
    records = list_gps_detections(limit=10000)
    return [
        {
            "detection_id": record["detection_id"],
            "latitude": record["latitude"],
            "longitude": record["longitude"],
            "severity": record["severity"],
            "confidence": record["confidence"],
            "timestamp": record["timestamp"],
            "gps_accuracy_m": record["gps_accuracy_m"],
            "gps_timestamp": record["gps_timestamp"],
            "location_source": record["location_source"],
            "location_verified": record["location_verified"],
            "risk_level": record["risk_level"],
            "road_condition": record["road_condition"],
            "source_type": record["source_type"],
        }
        for record in records
        if record["latitude"] is not None and record["longitude"] is not None
    ]


def analytics_summary() -> dict[str, Any]:
    records = filter_detection_history(limit=10000)
    sessions = list_session_summaries(limit=10000)
    gps_records = [record for record in records if record["latitude"] is not None and record["longitude"] is not None]
    return {
        "total_detections": len(records),
        "minor": sum(record["severity"] == "Minor" for record in records),
        "moderate": sum(record["severity"] == "Moderate" for record in records),
        "severe": sum(record["severity"] == "Severe" for record in records),
        "gps_tagged": len(gps_records),
        "without_gps": len(records) - len(gps_records),
        "total_sessions": len(sessions),
        "risk_distribution": {
            "low": sum(record["risk_level"] == "low" for record in records),
            "medium": sum(record["risk_level"] == "medium" for record in records),
            "high": sum(record["risk_level"] == "high" for record in records),
        },
        "source_distribution": {
            source: sum(record["source_type"] == source for record in records)
            for source in ("Image", "Video", "Webcam")
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
