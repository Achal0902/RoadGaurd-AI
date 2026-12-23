"""CSV and GPX GPS track parsing and synchronized timestamp lookup."""

from __future__ import annotations

import csv
import io
from bisect import bisect_left
from dataclasses import dataclass
from datetime import datetime, timezone
from math import isfinite
from xml.etree import ElementTree


@dataclass(frozen=True)
class GpsTrackPoint:
    latitude: float
    longitude: float
    timestamp_sec: float
    accuracy_m: float | None = None
    timestamp_iso: str | None = None


class GpsTrack:
    """A validated, timestamp-sorted GPS track."""

    def __init__(self, points: list[GpsTrackPoint]) -> None:
        if not points:
            raise ValueError("GPS track is empty.")
        normalized = sorted(points, key=lambda point: point.timestamp_sec)
        self.points = normalized
        self.timestamps = [point.timestamp_sec for point in normalized]

    def location_at(
        self,
        video_timestamp_sec: float,
        maximum_gap_sec: float = 2.0,
    ) -> GpsTrackPoint | None:
        """Return the nearest track point if it is within an explicit gap limit."""
        if not isfinite(video_timestamp_sec) or video_timestamp_sec < 0:
            return None
        index = bisect_left(self.timestamps, video_timestamp_sec)
        candidates = []
        if index > 0:
            candidates.append(self.points[index - 1])
        if index < len(self.points):
            candidates.append(self.points[index])
        if not candidates:
            return None
        nearest = min(
            candidates,
            key=lambda point: abs(point.timestamp_sec - video_timestamp_sec),
        )
        if abs(nearest.timestamp_sec - video_timestamp_sec) > maximum_gap_sec:
            return None
        return nearest


def _parse_timestamp(value: str) -> float:
    text = value.strip()
    if not text:
        raise ValueError("GPS track timestamp is missing.")
    try:
        number = float(text)
        if number > 10_000_000_000:
            number /= 1000.0
        return number
    except ValueError:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()


def parse_gpx(data: bytes) -> GpsTrack:
    """Parse latitude, longitude, timestamp, and optional accuracy from GPX."""
    try:
        root = ElementTree.fromstring(data)
    except ElementTree.ParseError as exc:
        raise ValueError("The uploaded file is not valid GPX XML.") from exc

    raw_points = []
    absolute_timestamps = []
    for element in root.iter():
        if element.tag.rsplit("}", 1)[-1] != "trkpt":
            continue
        latitude = float(element.attrib["lat"])
        longitude = float(element.attrib["lon"])
        time_element = next(
            (child for child in element if child.tag.rsplit("}", 1)[-1] == "time"),
            None,
        )
        if time_element is None or not time_element.text:
            raise ValueError("Every GPX track point must contain a timestamp.")
        absolute = _parse_timestamp(time_element.text)
        accuracy = None
        for child in element.iter():
            name = child.tag.rsplit("}", 1)[-1].lower()
            if name in {"accuracy", "accuracy_m", "gps_accuracy"} and child.text:
                accuracy = float(child.text)
                break
        raw_points.append((latitude, longitude, absolute, accuracy))
        absolute_timestamps.append(absolute)

    if not raw_points:
        raise ValueError("The GPX file contains no track points.")
    start = min(absolute_timestamps)
    points = [
        GpsTrackPoint(
            latitude=latitude,
            longitude=longitude,
            timestamp_sec=absolute - start,
            accuracy_m=accuracy,
            timestamp_iso=datetime.fromtimestamp(absolute, tz=timezone.utc).isoformat(),
        )
        for latitude, longitude, absolute, accuracy in raw_points
    ]
    return GpsTrack(_validated_track_points(points))


def parse_csv_track(data: bytes) -> GpsTrack:
    """Parse a CSV track with latitude, longitude, timestamp and optional accuracy."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("The CSV track must be UTF-8 encoded.") from exc
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        raise ValueError("The CSV track has no header row.")
    headers = {name.strip().lower(): name for name in reader.fieldnames if name}

    def find(*names: str) -> str | None:
        for name in names:
            if name in headers:
                return headers[name]
        return None

    latitude_name = find("latitude", "lat")
    longitude_name = find("longitude", "lon", "lng")
    timestamp_name = find("timestamp", "time", "datetime", "video_timestamp_sec")
    accuracy_name = find("accuracy", "gps_accuracy", "accuracy_m")
    if not latitude_name or not longitude_name or not timestamp_name:
        raise ValueError(
            "CSV track requires latitude, longitude, and timestamp columns."
        )

    absolute_values = []
    numeric_values = []
    parsed_rows = []
    for row in reader:
        latitude = float(row[latitude_name])
        longitude = float(row[longitude_name])
        timestamp_text = row[timestamp_name].strip()
        try:
            numeric = float(timestamp_text)
        except ValueError:
            numeric = None
        timestamp = _parse_timestamp(timestamp_text)
        if numeric is not None:
            numeric_values.append(numeric)
        absolute_values.append(timestamp)
        accuracy = (
            float(row[accuracy_name])
            if accuracy_name and row.get(accuracy_name)
            else None
        )
        timestamp_iso = None
        if numeric is not None and abs(numeric) >= 10_000_000:
            normalized = timestamp
            timestamp_iso = datetime.fromtimestamp(normalized, tz=timezone.utc).isoformat()
        elif numeric is None:
            timestamp_iso = datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat()
        parsed_rows.append((latitude, longitude, timestamp, accuracy, timestamp_iso))

    if not parsed_rows:
        raise ValueError("The CSV track contains no rows.")
    numeric_relative = bool(numeric_values) and len(numeric_values) == len(parsed_rows) and all(
        abs(value) < 10_000_000 for value in numeric_values
    )
    start = 0.0 if numeric_relative else min(absolute_values)
    points = [
        GpsTrackPoint(
            latitude=latitude,
            longitude=longitude,
            timestamp_sec=timestamp - start,
            accuracy_m=accuracy,
            timestamp_iso=timestamp_iso,
        )
        for latitude, longitude, timestamp, accuracy, timestamp_iso in parsed_rows
    ]
    return GpsTrack(_validated_track_points(points))


def _validated_track_points(points: list[GpsTrackPoint]) -> list[GpsTrackPoint]:
    validated = []
    for point in points:
        if not -90 <= point.latitude <= 90:
            raise ValueError("CSV/GPX track contains latitude outside -90 to 90.")
        if not -180 <= point.longitude <= 180:
            raise ValueError("CSV/GPX track contains longitude outside -180 to 180.")
        if point.accuracy_m is not None and (
            point.accuracy_m < 0 or not isfinite(point.accuracy_m)
        ):
            raise ValueError("GPS track accuracy cannot be negative.")
        validated.append(point)
    return validated
