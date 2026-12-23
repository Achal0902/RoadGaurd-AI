"""Reverse geocoding for validated browser coordinates using OpenStreetMap Nominatim."""

from __future__ import annotations

import json
import math
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Mapping

DEFAULT_NOMINATIM_URL = "https://nominatim.openstreetmap.org/reverse"
DEFAULT_USER_AGENT = "RoadGuardAI/1.0 (pothole-detection-system)"
CACHE_TTL_SECONDS = 600.0
FAILURE_TTL_SECONDS = 30.0
MIN_REQUEST_INTERVAL_SECONDS = 2.0
MIN_MOVEMENT_METERS = 25.0
EARTH_RADIUS_METERS = 6_371_000.0
MAX_CACHE_ENTRIES = 128

ADDRESS_FIELDS = (
    "full_address",
    "house_number",
    "road",
    "locality",
    "city",
    "district",
    "state",
    "country",
    "postcode",
)


@dataclass(frozen=True)
class AddressDetails:
    """Human-readable address fields reported by a reverse geocoding service."""

    full_address: str | None = None
    house_number: str | None = None
    road: str | None = None
    locality: str | None = None
    city: str | None = None
    district: str | None = None
    state: str | None = None
    country: str | None = None
    postcode: str | None = None

    def to_dict(self) -> dict[str, str | None]:
        return {field: getattr(self, field) for field in ADDRESS_FIELDS}

    def populated_fields(self) -> dict[str, str]:
        return {
            field: value
            for field, value in self.to_dict().items()
            if value
        }


def _clean_text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = " ".join(value.split()).strip()
    return cleaned or None


def _first_present(mapping: Mapping[str, Any], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        cleaned = _clean_text(mapping.get(key))
        if cleaned:
            return cleaned
    return None


def parse_nominatim_payload(payload: Mapping[str, Any]) -> AddressDetails | None:
    """Extract address fields without inventing values for missing keys."""
    if not isinstance(payload, Mapping):
        return None
    address = payload.get("address")
    if not isinstance(address, Mapping) or not address:
        return None
    components = {
        "house_number": _first_present(address, ("house_number", "building")),
        "road": _first_present(address, ("road", "pedestrian", "footway", "path")),
        "locality": _first_present(
            address, ("neighbourhood", "suburb", "locality", "quarter", "residential")
        ),
        "city": _first_present(
            address, ("village", "town", "city", "municipality", "hamlet", "county")
        ),
        "district": _first_present(
            address, ("district", "borough", "subdistrict", "ward")
        ),
        "state": _first_present(address, ("state", "region", "province")),
        "country": _first_present(address, ("country",)),
        "postcode": _first_present(address, ("postcode",)),
    }
    full_address = _clean_text(payload.get("display_name"))
    if full_address is None:
        full_address = ", ".join(value for value in components.values() if value) or None
    if full_address is None and not any(components.values()):
        return None
    return AddressDetails(full_address=full_address, **components)


def address_from_mapping(data: Any) -> AddressDetails | None:
    """Build address details from a validated dictionary or AddressDetails instance."""
    if isinstance(data, AddressDetails):
        return data
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except (TypeError, ValueError):
            return None
    if not isinstance(data, Mapping):
        return None
    fields = {
        field: _clean_text(data.get(field))
        for field in ADDRESS_FIELDS
    }
    if not any(fields.values()):
        return None
    return AddressDetails(**fields)


def serialize_address_details(address: AddressDetails | Mapping[str, Any] | None) -> str | None:
    """Serialize address details for storage, preserving only supplied fields."""
    details = address_from_mapping(address)
    if details is None:
        return None
    return json.dumps(details.populated_fields(), ensure_ascii=False, separators=(",", ":"))


def deserialize_address_details(raw: Any) -> dict[str, str] | None:
    """Parse stored address details into a plain dictionary."""
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        details = address_from_mapping(raw)
        return details.populated_fields() if details else None
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return None
    details = address_from_mapping(parsed)
    return details.populated_fields() if details else None


def _distance_m(lat_a: float, lon_a: float, lat_b: float, lon_b: float) -> float:
    lat1, lat2 = math.radians(lat_a), math.radians(lat_b)
    delta_lat = math.radians(lat_b - lat_a)
    delta_lon = math.radians(lon_b - lon_a)
    value = math.sin(delta_lat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(delta_lon / 2) ** 2
    return EARTH_RADIUS_METERS * 2 * math.asin(math.sqrt(min(1.0, value)))


class _GeocodeCache:
    """Thread-safe throttle and bounded cache for reverse geocoding calls."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[float, float], tuple[float, AddressDetails | None]] = OrderedDict()
        self._last_request_at = 0.0
        self._last_point: tuple[float, float] | None = None

    def get(self, key: tuple[float, float], now: float) -> tuple[bool, AddressDetails | None]:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return False, None
            cached_at, address = entry
            ttl = CACHE_TTL_SECONDS if address is not None else FAILURE_TTL_SECONDS
            if now - cached_at > ttl:
                del self._entries[key]
                return False, None
            self._entries.move_to_end(key)
            return True, address

    def store(self, key: tuple[float, float], address: AddressDetails | None, now: float) -> None:
        with self._lock:
            self._entries[key] = (now, address)
            self._entries.move_to_end(key)
            while len(self._entries) > MAX_CACHE_ENTRIES:
                self._entries.popitem(last=False)

    def should_request(
        self,
        key: tuple[float, float],
        now: float,
        *,
        force: bool,
        min_interval: float,
        min_movement_m: float,
    ) -> bool:
        with self._lock:
            if force:
                return True
            if now - self._last_request_at < min_interval:
                return False
            if self._last_point is None:
                return True
            return _distance_m(key[0], key[1], self._last_point[0], self._last_point[1]) >= min_movement_m

    def mark_request(
        self,
        key: tuple[float, float],
        now: float,
        *,
        min_interval: float,
        min_movement_m: float,
    ) -> None:
        with self._lock:
            self._last_request_at = now
            if self._last_point is None or _distance_m(
                key[0], key[1], self._last_point[0], self._last_point[1]
            ) >= min_movement_m:
                self._last_point = key

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._last_request_at = 0.0
            self._last_point = None


_cache = _GeocodeCache()


def reset_geocode_cache() -> None:
    """Clear cached address lookups and throttle state."""
    _cache.clear()


def reverse_geocode(
    latitude: float,
    longitude: float,
    *,
    force: bool = False,
    timeout: float = 5.0,
    min_interval: float = MIN_REQUEST_INTERVAL_SECONDS,
    min_movement_m: float = MIN_MOVEMENT_METERS,
) -> AddressDetails | None:
    """Resolve coordinates to a readable address; return None if unavailable."""
    try:
        lat, lon = float(latitude), float(longitude)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    key = (round(lat, 4), round(lon, 4))
    now = time.monotonic()
    hit, cached = _cache.get(key, now)
    if hit and not force:
        return cached
    if not _cache.should_request(
        key, now, force=force, min_interval=min_interval, min_movement_m=min_movement_m
    ):
        return cached

    endpoint = os.getenv("NOMINATIM_URL", DEFAULT_NOMINATIM_URL)
    user_agent = os.getenv("NOMINATIM_USER_AGENT", DEFAULT_USER_AGENT)
    query = urllib.parse.urlencode(
        {
            "format": "jsonv2",
            "lat": f"{lat:.7f}",
            "lon": f"{lon:.7f}",
            "zoom": 18,
            "addressdetails": 1,
            "accept-language": "en",
        }
    )
    request = urllib.request.Request(
        f"{endpoint}?{query}",
        headers={"User-Agent": user_agent, "Accept": "application/json"},
        method="GET",
    )
    address: AddressDetails | None = None
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        address = parse_nominatim_payload(payload)
    except (
        urllib.error.URLError,
        urllib.error.HTTPError,
        TimeoutError,
        OSError,
        UnicodeDecodeError,
        ValueError,
        TypeError,
    ):
        address = None
    finished = time.monotonic()
    _cache.mark_request(
        key, finished, min_interval=min_interval, min_movement_m=min_movement_m
    )
    _cache.store(key, address, finished)
    return address
