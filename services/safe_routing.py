"""OpenStreetMap geocoding/routing and database-aware route risk analysis."""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import asin, cos, isfinite, radians, sin, sqrt
from typing import Any, Iterable
from urllib.parse import quote_plus
from urllib.request import Request, urlopen


EARTH_RADIUS_METERS = 6_371_000.0


@dataclass(frozen=True)
class PlaceLocation:
    display_name: str
    latitude: float
    longitude: float


@dataclass(frozen=True)
class RouteOption:
    name: str
    distance_m: float
    duration_s: float
    geometry: list[tuple[float, float]]
    potholes: list[dict[str, Any]]
    risk_score: float
    risk_level: str
    risk_breakdown: dict[str, float]
    warning: str


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return great-circle distance between two coordinates."""
    p1, p2 = radians(lat1), radians(lat2)
    delta_lat = radians(lat2 - lat1)
    delta_lon = radians(lon2 - lon1)
    value = sin(delta_lat / 2) ** 2 + cos(p1) * cos(p2) * sin(delta_lon / 2) ** 2
    return EARTH_RADIUS_METERS * 2 * asin(sqrt(min(1.0, value)))


def _point_to_segment_m(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
) -> float:
    """Approximate point-to-polyline-segment distance in meters."""
    lat, lon = point
    slat, slon = start
    elat, elon = end
    delta_lat = elat - slat
    delta_lon = elon - slon
    if delta_lat == 0 and delta_lon == 0:
        return haversine_m(lat, lon, slat, slon)
    fraction = (
        (lat - slat) * delta_lat + (lon - slon) * delta_lon
    ) / (delta_lat * delta_lat + delta_lon * delta_lon)
    fraction = min(1.0, max(0.0, fraction))
    closest = (slat + fraction * delta_lat, slon + fraction * delta_lon)
    return haversine_m(lat, lon, closest[0], closest[1])


def point_distance_to_route_m(
    point: tuple[float, float],
    route_geometry: Iterable[tuple[float, float]],
) -> float:
    """Return the minimum distance from a point to the route geometry."""
    geometry = list(route_geometry)
    if not geometry:
        return float("inf")
    if len(geometry) == 1:
        return haversine_m(point[0], point[1], geometry[0][0], geometry[0][1])
    return min(
        _point_to_segment_m(point, geometry[index], geometry[index + 1])
        for index in range(len(geometry) - 1)
    )


def geocode_place(query: str, timeout_s: float = 15.0) -> PlaceLocation:
    """Geocode a place name using public Nominatim/OpenStreetMap data."""
    query = query.strip()
    if not query:
        raise ValueError("Source and destination are required.")
    url = (
        "https://nominatim.openstreetmap.org/search?"
        f"format=jsonv2&limit=1&q={quote_plus(query)}"
    )
    request = Request(
        url,
        headers={"User-Agent": "RoadGuard-AI/1.0 (safe-route-recommendation)"},
    )
    with urlopen(request, timeout=timeout_s) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not payload:
        raise ValueError(f"No OpenStreetMap location found for: {query}")
    latitude = float(payload[0]["lat"])
    longitude = float(payload[0]["lon"])
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise ValueError("Geocoding returned invalid coordinates.")
    return PlaceLocation(
        display_name=str(payload[0].get("display_name") or query),
        latitude=latitude,
        longitude=longitude,
    )


def get_alternative_routes(
    source: PlaceLocation,
    destination: PlaceLocation,
    timeout_s: float = 20.0,
) -> list[dict[str, Any]]:
    """Retrieve alternative routes from the public OSRM OpenStreetMap service."""
    url = (
        "https://router.project-osrm.org/route/v1/driving/"
        f"{source.longitude},{source.latitude};"
        f"{destination.longitude},{destination.latitude}"
        "?overview=full&geometries=geojson&alternatives=true&steps=false"
    )
    request = Request(
        url,
        headers={"User-Agent": "RoadGuard-AI/1.0 (safe-route-recommendation)"},
    )
    with urlopen(request, timeout=timeout_s) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if payload.get("code") != "Ok" or not payload.get("routes"):
        raise ValueError(payload.get("message") or "No routable OpenStreetMap route found.")
    return payload["routes"]


def parse_osrm_route(route: dict[str, Any], index: int) -> tuple[float, float, list[tuple[float, float]]]:
    """Extract distance, duration, and lat/lon geometry from an OSRM route."""
    distance_m = float(route["distance"])
    duration_s = float(route["duration"])
    coordinates = route["geometry"]["coordinates"]
    geometry = [(float(lon_lat[1]), float(lon_lat[0])) for lon_lat in coordinates]
    if len(geometry) < 2:
        raise ValueError("Routing returned an incomplete route geometry.")
    return distance_m, duration_s, geometry


def potholes_near_route(
    geometry: Iterable[tuple[float, float]],
    potholes: Iterable[dict[str, Any]],
    radius_m: float = 150.0,
) -> list[dict[str, Any]]:
    """Return only database potholes within a configurable route corridor."""
    if radius_m <= 0:
        raise ValueError("Route pothole radius must be positive.")
    matches = []
    for pothole in potholes:
        latitude = pothole.get("latitude")
        longitude = pothole.get("longitude")
        if (
            isinstance(latitude, bool)
            or isinstance(longitude, bool)
            or latitude is None
            or longitude is None
            or not isfinite(float(latitude))
            or not isfinite(float(longitude))
        ):
            continue
        distance = point_distance_to_route_m(
            (float(latitude), float(longitude)),
            geometry,
        )
        if distance <= radius_m:
            match = dict(pothole)
            match["distance_from_route_m"] = round(distance, 1)
            matches.append(match)
    return sorted(
        matches,
        key=lambda item: item["distance_from_route_m"],
    )


def calculate_route_risk(
    potholes: Iterable[dict[str, Any]],
) -> tuple[float, str, dict[str, float], str]:
    """Calculate explainable route risk from recorded severity and density."""
    route_potholes = list(potholes)
    severity_score = 0.0
    weights = {"Minor": 8.0, "Moderate": 18.0, "Severe": 32.0}
    for pothole in route_potholes:
        weight = weights.get(str(pothole.get("severity")), 8.0)
        confidence = pothole.get("confidence")
        if (
            isinstance(confidence, bool)
            or confidence is None
            or not isfinite(float(confidence))
        ):
            confidence = 0.5
        confidence = min(1.0, max(0.0, float(confidence)))
        severity_score += weight * confidence

    density_bonus = min(len(route_potholes) * 4.0, 40.0)
    score = min(100.0, severity_score + density_bonus)
    if score < 35:
        level = "Low"
        warning = "Low recorded pothole risk. Unsurveyed road sections cannot be confirmed safe."
    elif score < 70:
        level = "Moderate"
        warning = "Moderate recorded pothole risk. Drive cautiously in marked high-risk sections."
    else:
        level = "High"
        warning = "High recorded pothole risk. Reduce speed and consider an alternative route."
    breakdown = {
        "severity_confidence": round(severity_score, 1),
        "pothole_density": round(density_bonus, 1),
        "recorded_pothole_count": float(len(route_potholes)),
    }
    return round(score, 1), level, breakdown, warning


def build_route_comparison(
    raw_routes: Iterable[dict[str, Any]],
    potholes: Iterable[dict[str, Any]],
    radius_m: float = 150.0,
) -> list[RouteOption]:
    """Build route options with distance, risk, and nearby recorded potholes."""
    pothole_list = list(potholes)
    options = []
    for index, raw_route in enumerate(raw_routes):
        distance_m, duration_s, geometry = parse_osrm_route(raw_route, index)
        nearby = potholes_near_route(geometry, pothole_list, radius_m)
        risk_score, risk_level, breakdown, warning = calculate_route_risk(nearby)
        options.append(
            RouteOption(
                name=f"Route {index + 1}",
                distance_m=distance_m,
                duration_s=duration_s,
                geometry=geometry,
                potholes=nearby,
                risk_score=risk_score,
                risk_level=risk_level,
                risk_breakdown=breakdown,
                warning=warning,
            )
        )
    return options


def recommend_safest_route(options: Iterable[RouteOption]) -> RouteOption | None:
    """
    Rank routes by 75% recorded risk and 25% relative distance.

    Distance never removes recorded risk as the primary decision factor.
    """
    route_options = list(options)
    if not route_options:
        return None
    distances = [route.distance_m for route in route_options]
    minimum = min(distances)
    maximum = max(distances)
    span = maximum - minimum

    def composite(route: RouteOption) -> float:
        extra_distance_factor = (
            0.0 if span == 0 else ((route.distance_m - minimum) / span) * 100.0
        )
        return route.risk_score * 0.75 + extra_distance_factor * 0.25

    return min(route_options, key=lambda route: (composite(route), route.risk_score, route.distance_m))
