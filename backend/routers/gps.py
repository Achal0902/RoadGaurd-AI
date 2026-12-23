"""Browser GPS status and location API routes."""

from dataclasses import replace
from datetime import datetime, timezone

from fastapi import APIRouter

from backend.schemas import GPSLocationCreate
from backend.services import gps_status, set_current_gps
from services.geocoding import address_from_mapping
from services.gps_validation import GpsLocation, validate_gps_coordinates

router = APIRouter(prefix="/api/gps", tags=["gps"])


@router.get("/status")
def get_gps_status() -> dict[str, object]:
    return gps_status()


@router.post("/location")
def set_gps_location(payload: GPSLocationCreate) -> dict[str, object]:
    timestamp = payload.timestamp or datetime.now(timezone.utc)
    location = validate_gps_coordinates(
        payload.latitude,
        payload.longitude,
        payload.accuracy_m,
        timestamp.timestamp() * 1000,
    )
    if payload.address_details is not None:
        location = replace(location, address=address_from_mapping(payload.address_details))
    return set_current_gps(location, payload.source)
