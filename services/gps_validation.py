"""Pure GPS data validation shared by UI and persistence code."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from math import isfinite
from numbers import Real

from services.geocoding import AddressDetails


@dataclass(frozen=True)
class GpsLocation:
    """Validated browser or manually supplied geolocation data."""

    latitude: float
    longitude: float
    accuracy_m: float | None
    timestamp: str | None
    address: AddressDetails | None = None


def validate_gps_coordinates(
    latitude: Real,
    longitude: Real,
    accuracy_m: Real,
    timestamp_ms: Real,
) -> GpsLocation:
    """Validate location values without manufacturing coordinates."""
    values = (latitude, longitude, accuracy_m, timestamp_ms)
    if not all(isinstance(value, Real) and isfinite(float(value)) for value in values):
        raise ValueError("GPS values must be finite numbers.")
    if not -90.0 <= float(latitude) <= 90.0:
        raise ValueError("Latitude must be between -90 and 90 degrees.")
    if not -180.0 <= float(longitude) <= 180.0:
        raise ValueError("Longitude must be between -180 and 180 degrees.")
    if float(accuracy_m) < 0:
        raise ValueError("GPS accuracy cannot be negative.")
    if float(timestamp_ms) < 0:
        raise ValueError("GPS timestamp cannot be negative.")
    timestamp = datetime.fromtimestamp(
        float(timestamp_ms) / 1000.0, tz=timezone.utc
    ).isoformat()
    return GpsLocation(
        latitude=float(latitude),
        longitude=float(longitude),
        accuracy_m=float(accuracy_m),
        timestamp=timestamp,
    )
