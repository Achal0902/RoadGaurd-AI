"""Persistence and duplicate-identification operations."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from math import asin, cos, isfinite, radians, sin, sqrt
from typing import Any
from uuid import uuid4

from sqlalchemy import select

from database.connection import database_session, initialize_database
from database.models import DetectionSession, PotholeDetection
from services.geocoding import deserialize_address_details, serialize_address_details
from services.gps_validation import validate_gps_coordinates

EARTH_RADIUS_METERS = 6_371_000.0


class DatabaseValidationError(ValueError):
    """Raised when an event cannot be safely persisted."""


def _event_timestamp(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise DatabaseValidationError("Event timestamp must be ISO-8601.") from exc
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _validated_location(
    event: dict[str, Any],
) -> tuple[float | None, float | None, datetime | None, bool]:
    latitude = event.get("latitude")
    longitude = event.get("longitude")
    accuracy = event.get("gps_accuracy_m")
    if latitude is None and longitude is None:
        return None, None, None, False
    if latitude is None or longitude is None:
        raise DatabaseValidationError(
            "Latitude and longitude must be provided together."
        )
    raw_gps_timestamp = event.get("gps_timestamp")
    timestamp = _event_timestamp(raw_gps_timestamp) if raw_gps_timestamp else None
    if not -90 <= float(latitude) <= 90:
        raise DatabaseValidationError("Latitude must be between -90 and 90 degrees.")
    if not -180 <= float(longitude) <= 180:
        raise DatabaseValidationError("Longitude must be between -180 and 180 degrees.")
    if accuracy is not None:
        accuracy_value = float(accuracy)
        if not isfinite(accuracy_value) or accuracy_value < 0:
            raise DatabaseValidationError("GPS accuracy cannot be negative.")
    location_verified = bool(event.get("location_verified", False))
    return float(latitude), float(longitude), timestamp, location_verified


def risk_level_for_severity(severity: str) -> str:
    """Map the existing rule-based severity to a persisted risk label."""
    levels = {"Minor": "low", "Moderate": "medium", "Severe": "high"}
    try:
        return levels[severity]
    except KeyError as exc:
        raise DatabaseValidationError(f"Unknown severity: {severity}") from exc


def insert_detection(event: dict[str, Any]) -> PotholeDetection:
    """Insert one event; nearby records are never merged automatically."""
    initialize_database()
    latitude, longitude, gps_timestamp, location_verified = _validated_location(event)
    confidence = float(event["confidence"])
    if not isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise DatabaseValidationError("Confidence must be between 0 and 1.")
    timestamp = _event_timestamp(event["timestamp"])
    bbox = event.get("bbox")
    if bbox is not None:
        if len(bbox) != 4:
            raise DatabaseValidationError("Bounding box must contain four coordinates.")
        bbox_values = tuple(float(value) for value in bbox)
    else:
        bbox_values = (None, None, None, None)
    record = PotholeDetection(
        detection_id=event.get("detection_id") or str(uuid4()),
        session_id=event.get("session_id"),
        latitude=latitude,
        longitude=longitude,
        severity=event["severity"],
        confidence=confidence,
        timestamp=timestamp,
        source_type=event["source_type"],
        gps_accuracy_m=(
            float(event["gps_accuracy_m"]) if event.get("gps_accuracy_m") is not None else None
        ),
        gps_timestamp=gps_timestamp,
        location_source=event["location_source"],
        location_verified=location_verified,
        road_condition=event["road_condition"],
        risk_level=event["risk_level"],
        status=event.get("status", "new"),
        object_class=event.get("object_class", "pothole"),
        bbox_x1=bbox_values[0],
        bbox_y1=bbox_values[1],
        bbox_x2=bbox_values[2],
        bbox_y2=bbox_values[3],
        frame_number=event.get("frame_number"),
        image_width=event.get("image_width"),
        image_height=event.get("image_height"),
        original_filename=event.get("original_filename"),
        video_timestamp_sec=event.get("video_timestamp_sec"),
        recommended_speed_kmh=event.get("recommended_speed_kmh"),
        address_details=serialize_address_details(event.get("address_details")),
        original_image_reference=event.get("original_image_reference"),
        annotated_image_reference=event.get("annotated_image_reference"),
        annotated_video_reference=event.get("annotated_video_reference"),
    )
    with database_session() as session:
        session.add(record)
        session.flush()
        session.refresh(record)
        if record.session_id:
            summary = session.get(DetectionSession, record.session_id)
            if summary is None:
                summary = DetectionSession(
                    session_id=record.session_id,
                    source_type=record.source_type,
                    original_filename=record.original_filename,
                    started_at=timestamp,
                    completed_at=None,
                    frame_count=0,
                    detection_count=0,
                    minor_count=0,
                    moderate_count=0,
                    severe_count=0,
                    road_condition=record.road_condition,
                    risk_level=record.risk_level,
                    recommended_speed_kmh=record.recommended_speed_kmh,
                    status="active",
                )
                session.add(summary)
                session.flush()
            summary.detection_count = (summary.detection_count or 0) + 1
            if record.severity == "Minor":
                summary.minor_count = (summary.minor_count or 0) + 1
            elif record.severity == "Moderate":
                summary.moderate_count = (summary.moderate_count or 0) + 1
            elif record.severity == "Severe":
                summary.severe_count = (summary.severe_count or 0) + 1
            if record.frame_number is not None:
                summary.frame_count = max(summary.frame_count or 0, record.frame_number)
            summary.road_condition = record.road_condition
            summary.risk_level = record.risk_level
            summary.recommended_speed_kmh = record.recommended_speed_kmh
    return record


def _session_to_dict(record: DetectionSession) -> dict[str, Any]:
    return {
        "session_id": record.session_id,
        "source_type": record.source_type,
        "original_filename": record.original_filename,
        "started_at": record.started_at.isoformat(),
        "completed_at": record.completed_at.isoformat() if record.completed_at else None,
        "frame_count": record.frame_count,
        "detection_count": record.detection_count,
        "minor_count": record.minor_count,
        "moderate_count": record.moderate_count,
        "severe_count": record.severe_count,
        "road_condition": record.road_condition,
        "risk_level": record.risk_level,
        "recommended_speed_kmh": record.recommended_speed_kmh,
        "status": record.status,
    }


def start_session(
    session_id: str,
    source_type: str,
    *,
    original_filename: str | None = None,
    started_at: datetime | None = None,
) -> dict[str, Any]:
    """Create or retrieve a session summary before processing begins."""
    if not session_id:
        raise ValueError("session_id is required")
    initialize_database()
    with database_session() as db:
        record = db.get(DetectionSession, session_id)
        if record is None:
            record = DetectionSession(
                session_id=session_id,
                source_type=source_type,
                original_filename=original_filename,
                started_at=started_at or datetime.now(timezone.utc),
                completed_at=None,
                frame_count=0,
                detection_count=0,
                minor_count=0,
                moderate_count=0,
                severe_count=0,
                road_condition=None,
                risk_level=None,
                recommended_speed_kmh=None,
                status="active",
            )
            db.add(record)
            db.flush()
    return _session_to_dict(record)


def finalize_session(
    session_id: str,
    *,
    frame_count: int | None = None,
    road_condition: str | None = None,
    risk_level: str | None = None,
    recommended_speed_kmh: int | None = None,
) -> dict[str, Any] | None:
    """Mark a detection session complete and persist final summary values."""
    if not session_id:
        raise ValueError("session_id is required")
    initialize_database()
    with database_session() as db:
        record = db.get(DetectionSession, session_id)
        if record is None:
            return None
        if frame_count is not None:
            record.frame_count = max(record.frame_count or 0, frame_count)
        if road_condition is not None:
            record.road_condition = road_condition
        if risk_level is not None:
            record.risk_level = risk_level
        if recommended_speed_kmh is not None:
            record.recommended_speed_kmh = recommended_speed_kmh
        record.completed_at = datetime.now(timezone.utc)
        record.status = "completed"
    return _session_to_dict(record)


def get_session_summary(session_id: str) -> dict[str, Any] | None:
    """Retrieve one persisted session summary."""
    initialize_database()
    with database_session() as db:
        record = db.get(DetectionSession, session_id)
        return _session_to_dict(record) if record else None


def list_session_summaries(limit: int = 100) -> list[dict[str, Any]]:
    """Return recent session summaries, newest first."""
    if limit < 1:
        raise ValueError("limit must be positive")
    initialize_database()
    with database_session() as db:
        records = db.scalars(
            select(DetectionSession)
            .order_by(DetectionSession.started_at.desc())
            .limit(limit)
        ).all()
        return [_session_to_dict(record) for record in records]


def _to_dict(record: PotholeDetection) -> dict[str, Any]:
    return {
        "detection_id": record.detection_id,
        "session_id": record.session_id,
        "latitude": record.latitude,
        "longitude": record.longitude,
        "severity": record.severity,
        "confidence": record.confidence,
        "timestamp": record.timestamp.isoformat(),
        "source_type": record.source_type,
        "gps_accuracy_m": record.gps_accuracy_m,
        "gps_timestamp": record.gps_timestamp.isoformat() if record.gps_timestamp else None,
        "location_source": record.location_source,
        "location_verified": record.location_verified,
        "road_condition": record.road_condition,
        "risk_level": record.risk_level,
        "status": record.status,
        "object_class": record.object_class,
        "bbox": (
            record.bbox_x1,
            record.bbox_y1,
            record.bbox_x2,
            record.bbox_y2,
        ) if record.bbox_x1 is not None else None,
        "frame_number": record.frame_number,
        "image_width": record.image_width,
        "image_height": record.image_height,
        "original_filename": record.original_filename,
        "video_timestamp_sec": record.video_timestamp_sec,
        "recommended_speed_kmh": record.recommended_speed_kmh,
        "address_details": deserialize_address_details(record.address_details),
        "original_image_reference": record.original_image_reference,
        "annotated_image_reference": record.annotated_image_reference,
        "annotated_video_reference": record.annotated_video_reference,
    }


def list_detections(limit: int = 100) -> list[dict[str, Any]]:
    """Return recent persisted detections."""
    if limit < 1:
        raise ValueError("limit must be positive")
    initialize_database()
    with database_session() as session:
        records = session.scalars(
            select(PotholeDetection)
            .order_by(PotholeDetection.timestamp.desc())
            .limit(limit)
        ).all()
    return [_to_dict(record) for record in records]


def list_gps_detections(limit: int = 10000) -> list[dict[str, Any]]:
    """Return only records with both validated coordinates."""
    if limit < 1:
        raise ValueError("limit must be positive")
    initialize_database()
    with database_session() as session:
        records = session.scalars(
            select(PotholeDetection)
            .where(
                PotholeDetection.latitude.is_not(None),
                PotholeDetection.longitude.is_not(None),
            )
            .order_by(PotholeDetection.timestamp.desc())
            .limit(limit)
        ).all()
    return [_to_dict(record) for record in records]


def get_detection(detection_id: str) -> dict[str, Any] | None:
    """Retrieve one detection record by its unique ID."""
    if not detection_id:
        return None
    initialize_database()
    with database_session() as db:
        record = db.get(PotholeDetection, detection_id)
        return _to_dict(record) if record else None


def filter_detection_history(
    *,
    start_date: date | None = None,
    end_date: date | None = None,
    severities: list[str] | tuple[str, ...] | None = None,
    source_types: list[str] | tuple[str, ...] | None = None,
    session_id: str | None = None,
    gps_available: bool | None = None,
    detection_id: str | None = None,
    limit: int = 10000,
) -> list[dict[str, Any]]:
    """Retrieve persisted detection history using read-only SQL filters."""
    if limit < 1:
        raise ValueError("limit must be positive")
    initialize_database()
    statement = select(PotholeDetection)

    if start_date is not None:
        statement = statement.where(
            PotholeDetection.timestamp >= datetime.combine(
                start_date, time.min, tzinfo=timezone.utc
            )
        )
    if end_date is not None:
        statement = statement.where(
            PotholeDetection.timestamp <= datetime.combine(
                end_date, time.max, tzinfo=timezone.utc
            )
        )
    if severities:
        statement = statement.where(PotholeDetection.severity.in_(severities))
    if source_types:
        statement = statement.where(PotholeDetection.source_type.in_(source_types))
    if session_id:
        statement = statement.where(PotholeDetection.session_id == session_id)
    if gps_available is True:
        statement = statement.where(
            PotholeDetection.latitude.is_not(None),
            PotholeDetection.longitude.is_not(None),
        )
    if gps_available is False:
        statement = statement.where(
            PotholeDetection.latitude.is_(None)
        )
    if detection_id:
        statement = statement.where(
            PotholeDetection.detection_id.contains(detection_id.strip())
        )

    statement = statement.order_by(PotholeDetection.timestamp.desc()).limit(limit)
    with database_session() as db:
        records = db.scalars(statement).all()
        return [_to_dict(record) for record in records]


def haversine_distance_m(
    latitude_a: float,
    longitude_a: float,
    latitude_b: float,
    longitude_b: float,
) -> float:
    """Calculate the great-circle distance between two GPS points."""
    lat1, lat2 = radians(latitude_a), radians(latitude_b)
    delta_lat = radians(latitude_b - latitude_a)
    delta_lon = radians(longitude_b - longitude_a)
    value = sin(delta_lat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(delta_lon / 2) ** 2
    return EARTH_RADIUS_METERS * 2 * asin(sqrt(min(1.0, value)))


def find_nearby_detections(
    latitude: float,
    longitude: float,
    radius_m: float = 25.0,
    within_seconds: float | None = None,
) -> list[dict[str, Any]]:
    """Return nearby candidates for review; never merge them automatically."""
    validate_gps_coordinates(latitude, longitude, 0.0, datetime.now().timestamp() * 1000)
    if radius_m <= 0 or not isfinite(radius_m):
        raise ValueError("radius_m must be a positive finite number.")
    initialize_database()
    cutoff = None
    if within_seconds is not None:
        if within_seconds <= 0 or not isfinite(within_seconds):
            raise ValueError("within_seconds must be positive and finite.")
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=within_seconds)
    with database_session() as session:
        statement = select(PotholeDetection).where(
            PotholeDetection.latitude.is_not(None),
            PotholeDetection.longitude.is_not(None),
        )
        if cutoff is not None:
            statement = statement.where(PotholeDetection.timestamp >= cutoff)
        records = session.scalars(statement).all()
    candidates = []
    for record in records:
        distance = haversine_distance_m(latitude, longitude, record.latitude, record.longitude)
        if distance <= radius_m:
            item = _to_dict(record)
            item["distance_m"] = distance
            candidates.append(item)
    return candidates
