"""Session-scoped pothole event records and webcam throttling."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any


@dataclass(frozen=True)
class PotholeEvent:
    session_id: str
    confidence: float
    severity: str
    timestamp: str
    gps_timestamp: str | None
    source_type: str
    gps_accuracy_m: float | None
    location_source: str
    location_verified: bool
    latitude: float | None
    longitude: float | None
    bbox: tuple[float, float, float, float]
    road_condition: str
    risk_level: str
    status: str
    object_class: str
    bbox_x1: float
    bbox_y1: float
    bbox_x2: float
    bbox_y2: float
    frame_number: int | None
    image_width: int
    image_height: int
    original_filename: str | None
    video_timestamp_sec: float | None
    recommended_speed_kmh: int
    original_image_reference: str | None
    annotated_image_reference: str | None
    annotated_video_reference: str | None
    address_details: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def bbox_iou(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    """Return intersection-over-union for two pixel-space boxes."""
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    first_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    second_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


def should_record_detection(
    detection_bbox: tuple[float, float, float, float],
    recent: list[dict[str, Any]],
    now: float,
    cooldown_seconds: float = 3.0,
    iou_threshold: float = 0.5,
) -> bool:
    """Throttle repeated frames while allowing a later re-detection event."""
    for event in recent:
        if now - float(event["_monotonic"]) < cooldown_seconds and bbox_iou(
            detection_bbox, tuple(event["bbox"])
        ) >= iou_threshold:
            return False
    return True
