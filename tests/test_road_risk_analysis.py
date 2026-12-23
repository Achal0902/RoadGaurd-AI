"""Tests for explainable rule-based road risk analysis."""

from app.detection import (
    Detection,
    RoadRiskConfig,
    calculate_road_risk,
    get_risk_speed_recommendation,
    repeated_location_count,
    run_analysis,
)


def _detection(x2: float, confidence: float = 0.9) -> Detection:
    width, height = 1000, 1000
    return Detection(
        bbox=(0.0, 0.0, x2, 10.0),
        confidence=confidence,
        frame_width=width,
        frame_height=height,
    )


def test_no_detections_are_low_risk() -> None:
    analysis = run_analysis([])
    assert analysis.risk_level == "Low"
    assert analysis.road_risk_score == 0.0
    assert analysis.condition == "Good"
    assert analysis.speed_kmh == 60


def test_confidence_changes_risk_score() -> None:
    low_confidence = run_analysis([_detection(200.0, 0.2)])
    high_confidence = run_analysis([_detection(200.0, 0.95)])
    assert high_confidence.road_risk_score > low_confidence.road_risk_score


def test_density_adds_configurable_bonus() -> None:
    detections = [Detection(
        bbox=(0.0, 0.0, 300.0, 300.0),
        confidence=0.9,
        frame_width=1000,
        frame_height=1000,
    ) for _ in range(6)]
    score, risk, breakdown, density = calculate_road_risk(detections)
    assert density == 6
    assert breakdown["density"] == 24.0
    assert risk == "High"
    assert score <= 100.0


def test_repeated_locations_are_capped() -> None:
    detections = [_detection(100.0)]
    config = RoadRiskConfig(repeated_location_bonus=10.0, repeated_location_cap=30.0)
    score, _, breakdown, _ = calculate_road_risk(
        detections,
        repeated_location_count=20,
        config=config,
    )
    assert breakdown["repeated_locations"] == 30.0
    assert score <= 100.0


def test_repeated_location_coordinate_clustering() -> None:
    count = repeated_location_count(
        [(23.0225, 72.5714), (23.0226, 72.5715), (23.5000, 72.8000)],
        radius_m=25,
    )
    assert count == 1


def test_documented_risk_speed_mapping() -> None:
    assert get_risk_speed_recommendation("Low") == 60
    assert get_risk_speed_recommendation("Moderate") == 40
    assert get_risk_speed_recommendation("High") == 20


def test_custom_risk_thresholds_are_supported() -> None:
    config = RoadRiskConfig(low_risk_threshold=20.0, high_risk_threshold=40.0)
    detections = [Detection(
        bbox=(0.0, 0.0, 300.0, 300.0),
        confidence=0.99,
        frame_width=1000,
        frame_height=1000,
    )]
    _, risk, _, _ = calculate_road_risk(detections, config=config)
    assert risk == "Moderate"
