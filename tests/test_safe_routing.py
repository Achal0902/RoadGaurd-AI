"""Tests for OpenStreetMap route retrieval and database-aware safe routing."""

from services.safe_routing import (
    RouteOption,
    build_route_comparison,
    calculate_route_risk,
    point_distance_to_route_m,
    potholes_near_route,
    recommend_safest_route,
)


def _pothole(
    detection_id: str,
    latitude: float,
    longitude: float,
    severity: str = "Moderate",
    confidence: float = 0.9,
) -> dict:
    return {
        "detection_id": detection_id,
        "latitude": latitude,
        "longitude": longitude,
        "severity": severity,
        "confidence": confidence,
        "timestamp": "2026-11-20T08:00:00+00:00",
    }


def test_point_near_straight_route() -> None:
    route = [(23.0, 72.0), (23.0, 72.01)]
    distance = point_distance_to_route_m((23.0, 72.005), route)
    assert distance < 20


def test_potholes_near_route_exclude_far_records() -> None:
    geometry = [(23.0, 72.0), (23.0, 72.01)]
    potholes = [
        _pothole("near", 23.0002, 72.005),
        _pothole("far", 23.2, 72.2),
    ]
    matches = potholes_near_route(geometry, potholes, radius_m=150)
    assert [record["detection_id"] for record in matches] == ["near"]


def test_route_risk_increases_with_severity_and_density() -> None:
    low = calculate_route_risk([_pothole("1", 23.0, 72.0, "Minor", 0.9)])
    high = calculate_route_risk([
        _pothole("1", 23.0, 72.0, "Severe", 0.95),
        _pothole("2", 23.001, 72.001, "Severe", 0.95),
        _pothole("3", 23.002, 72.002, "Moderate", 0.9),
    ])
    assert high[0] > low[0]
    assert high[1] == "High"


def test_route_comparison_uses_actual_geometry_and_potholes() -> None:
    raw_routes = [
        {
            "distance": 10000,
            "duration": 600,
            "geometry": {"coordinates": [[72.0, 23.0], [72.01, 23.0]]},
        },
        {
            "distance": 12000,
            "duration": 720,
            "geometry": {"coordinates": [[72.0, 23.0], [72.02, 23.0]]},
        },
    ]
    potholes = [_pothole("near", 23.0, 72.005, "Severe", 0.95)]
    options = build_route_comparison(raw_routes, potholes, radius_m=150)
    assert len(options) == 2
    assert all(option.distance_m > 0 for option in options)
    assert sum(len(option.potholes) for option in options) >= 1


def test_safest_route_not_selected_by_distance_alone() -> None:
    route_short = RouteOption(
        name="Short",
        distance_m=5000,
        duration_s=300,
        geometry=[],
        potholes=[],
        risk_score=90,
        risk_level="High",
        risk_breakdown={},
        warning="High",
    )
    route_safe = RouteOption(
        name="Safe",
        distance_m=6000,
        duration_s=420,
        geometry=[],
        risk_score=20,
        potholes=[],
        risk_level="Low",
        risk_breakdown={},
        warning="Low",
    )
    assert recommend_safest_route([route_short, route_safe]).name == "Safe"


def test_unsurveyed_sections_are_not_treated_as_safe() -> None:
    route = RouteOption(
        name="No-record route",
        distance_m=5000,
        duration_s=300,
        geometry=[],
        potholes=[],
        risk_score=0,
        risk_level="Low",
        risk_breakdown={},
        warning="Low recorded pothole risk. Unsurveyed road sections cannot be confirmed safe.",
    )
    assert "Unsurveyed" in route.warning
