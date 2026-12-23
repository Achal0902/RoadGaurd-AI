"""Folium map rendering for persisted GPS-tagged potholes."""

from __future__ import annotations

from datetime import date, datetime, time, timezone
from html import escape
from math import isfinite
from numbers import Real
from typing import Any

import folium
from folium.plugins import HeatMap, MarkerCluster
from streamlit_folium import st_folium


SEVERITY_COLORS = {
    "Minor": "green",
    "Moderate": "orange",
    "Severe": "red",
}
SEVERITIES = tuple(SEVERITY_COLORS)
CURRENT_LOCATION_COLOR = "blue"
DEFAULT_MAP_CENTER = (20.5937, 78.9629)


def _valid_point(latitude: Any, longitude: Any) -> bool:
    """Return True only for finite coordinates inside geographic ranges."""
    if isinstance(latitude, bool) or isinstance(longitude, bool):
        return False
    if not isinstance(latitude, Real) or not isinstance(longitude, Real):
        return False
    lat, lon = float(latitude), float(longitude)
    return (
        isfinite(lat)
        and isfinite(lon)
        and -90.0 <= lat <= 90.0
        and -180.0 <= lon <= 180.0
    )


def has_valid_coordinates(record: dict[str, Any]) -> bool:
    """Guard against incomplete coordinates being shown as real markers."""
    return _valid_point(record.get("latitude"), record.get("longitude"))


def _record_datetime(record: dict[str, Any]) -> datetime | None:
    raw = record.get("timestamp")
    if not isinstance(raw, str) or not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def filter_detections(
    records: list[dict[str, Any]],
    severities: list[str] | tuple[str, ...],
    start_date: date | None,
    end_date: date | None,
    max_gps_accuracy_m: float | None = None,
) -> list[dict[str, Any]]:
    """Return only GPS-valid records matching the selected filters."""
    start = datetime.combine(start_date, time.min, tzinfo=timezone.utc) if start_date else None
    end = datetime.combine(end_date, time.max, tzinfo=timezone.utc) if end_date else None
    filtered = []
    for record in records:
        if not has_valid_coordinates(record):
            continue
        if severities and record.get("severity") not in severities:
            continue
        timestamp = _record_datetime(record)
        if (start or end) and timestamp is None:
            continue
        if start and timestamp < start:
            continue
        if end and timestamp > end:
            continue
        if max_gps_accuracy_m is not None:
            accuracy = record.get("gps_accuracy_m")
            if (
                isinstance(accuracy, bool)
                or not isinstance(accuracy, Real)
                or not isfinite(float(accuracy))
                or float(accuracy) > max_gps_accuracy_m
            ):
                continue
        filtered.append(record)
    return filtered


def record_date(record: dict[str, Any]) -> date | None:
    """Return the UTC calendar date of a persisted record, if parseable."""
    parsed = _record_datetime(record)
    return parsed.date() if parsed is not None else None


def severity_statistics(records: list[dict[str, Any]]) -> dict[str, int]:
    """Count filtered records by severity."""
    return {severity: sum(r.get("severity") == severity for r in records) for severity in SEVERITIES}


def road_risk_statistics(records: list[dict[str, Any]]) -> dict[str, int]:
    """Count filtered records by persisted low/medium/high road risk."""
    names = ("low", "medium", "high")
    return {name: sum(str(r.get("risk_level", "")).lower() == name for r in records) for name in names}


def _format_number(value: Any, spec: str) -> str:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(float(value)):
        return "—"
    return format(float(value), spec)


def _popup_html(record: dict[str, Any]) -> str:
    """Build escaped popup content from a persisted record."""
    confidence = _format_number(record.get("confidence"), ".1%")
    accuracy = _format_number(record.get("gps_accuracy_m"), ".1f")
    fields = (
        ("Detection ID", record.get("detection_id")),
        ("Latitude", _format_number(record.get("latitude"), ".6f")),
        ("Longitude", _format_number(record.get("longitude"), ".6f")),
        ("Severity", record.get("severity")),
        ("Confidence", confidence),
        ("Timestamp", record.get("timestamp")),
        ("GPS accuracy", f"{accuracy} m" if accuracy != "—" else "—"),
        ("Source type", record.get("source_type")),
    )
    rows = "".join(
        f"<tr><th style='text-align:left;padding-right:10px'>{escape(str(label))}</th>"
        f"<td>{escape('—' if value is None else str(value))}</td></tr>"
        for label, value in fields
    )
    return f"<div style='font-size:13px'><table>{rows}</table></div>"


def build_map(
    records: list[dict[str, Any]],
    current_location: Any | None = None,
    *,
    clustered: bool = False,
    show_heatmap: bool = False,
) -> folium.Map:
    """Create a map with pothole markers and a separate current-location marker."""
    mappable = [record for record in records if has_valid_coordinates(record)]
    points = [(float(r["latitude"]), float(r["longitude"])) for r in mappable]
    location_point = None
    if current_location is not None and _valid_point(
        getattr(current_location, "latitude", None),
        getattr(current_location, "longitude", None),
    ):
        location_point = (
            float(current_location.latitude),
            float(current_location.longitude),
        )
        points.append(location_point)

    if points:
        center = (
            sum(point[0] for point in points) / len(points),
            sum(point[1] for point in points) / len(points),
        )
    else:
        center = DEFAULT_MAP_CENTER
    pothole_map = folium.Map(
        location=center,
        zoom_start=13 if points else 5,
        tiles="OpenStreetMap",
    )

    marker_container = pothole_map
    if clustered:
        marker_container = MarkerCluster(
            name="Pothole clusters",
            show=True,
        ).add_to(pothole_map)

    if show_heatmap:
        HeatMap(
            [(float(r["latitude"]), float(r["longitude"])) for r in mappable],
            name="Pothole density",
            radius=18,
            blur=12,
            max_zoom=13,
        ).add_to(pothole_map)

    for record in mappable:
        severity = record.get("severity")
        color = SEVERITY_COLORS.get(severity, "gray")
        folium.Marker(
            location=(float(record["latitude"]), float(record["longitude"])),
            popup=folium.Popup(_popup_html(record), max_width=360),
            tooltip=f"{severity} pothole",
            icon=folium.Icon(color=color, icon="warning-sign", prefix="glyphicon"),
        ).add_to(marker_container)

    if location_point is not None:
        accuracy = _format_number(getattr(current_location, "accuracy_m", None), ".1f")
        accuracy_text = f"<br>Accuracy: {accuracy} m" if accuracy != "—" else ""
        folium.Marker(
            location=location_point,
            popup=folium.Popup(
                f"Current user location{accuracy_text}",
                max_width=260,
            ),
            tooltip="Current user location",
            icon=folium.Icon(
                color=CURRENT_LOCATION_COLOR,
                icon="user",
                prefix="glyphicon",
            ),
        ).add_to(pothole_map)
    return pothole_map


def render_map(pothole_map: folium.Map) -> None:
    """Render a Folium map in Streamlit."""
    st_folium(pothole_map, use_container_width=True, returned_objects=[])
