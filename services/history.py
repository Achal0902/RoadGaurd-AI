"""Read-only history table shaping and CSV export helpers."""

from __future__ import annotations

import csv
from io import StringIO
from typing import Any


HISTORY_COLUMNS = (
    "detection_id",
    "session_id",
    "pothole_count",
    "severity",
    "confidence",
    "timestamp",
    "source_type",
    "latitude",
    "longitude",
    "gps_accuracy_m",
    "road_condition",
    "risk_level",
)


def shape_history_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert database records into stable table rows."""
    rows = []
    for record in records:
        rows.append({
            "detection_id": record.get("detection_id"),
            "session_id": record.get("session_id"),
            "pothole_count": 1,
            "severity": record.get("severity"),
            "confidence": record.get("confidence"),
            "timestamp": record.get("timestamp"),
            "source_type": record.get("source_type"),
            "latitude": record.get("latitude"),
            "longitude": record.get("longitude"),
            "gps_accuracy_m": record.get("gps_accuracy_m"),
            "road_condition": record.get("road_condition"),
            "risk_level": record.get("risk_level"),
            "frame_number": record.get("frame_number"),
            "video_timestamp_sec": record.get("video_timestamp_sec"),
            "gps_timestamp": record.get("gps_timestamp"),
            "location_source": record.get("location_source"),
        })
    return rows


def history_statistics(records: list[dict[str, Any]]) -> dict[str, int]:
    """Calculate overall and severity totals for filtered history."""
    return {
        "total": len(records),
        "minor": sum(record.get("severity") == "Minor" for record in records),
        "moderate": sum(record.get("severity") == "Moderate" for record in records),
        "severe": sum(record.get("severity") == "Severe" for record in records),
    }


def history_to_csv(records: list[dict[str, Any]]) -> bytes:
    """Serialize history records as UTF-8 CSV bytes."""
    rows = shape_history_rows(records)
    output = StringIO()
    fieldnames = HISTORY_COLUMNS + (
        "frame_number",
        "video_timestamp_sec",
        "gps_timestamp",
        "location_source",
    )
    writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return output.getvalue().encode("utf-8-sig")
