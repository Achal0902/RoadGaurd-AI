"""Pydantic request and response models for the RoadGuard API."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


LocationSource = Literal[
    "Browser GPS",
    "Manually associated location",
    "Imported GPS track",
    "Unavailable",
]


class DetectionCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str | None = Field(default=None, max_length=36)
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    gps_accuracy_m: float | None = Field(default=None, ge=0)
    gps_timestamp: datetime | None = None
    location_source: LocationSource = "Unavailable"
    location_verified: bool = False
    address_details: dict[str, str | None] | None = None
    severity: Literal["Minor", "Moderate", "Severe"]
    confidence: float = Field(ge=0, le=1)
    timestamp: datetime | None = None
    source_type: Literal["Image", "Video", "Webcam"]
    frame_number: int | None = Field(default=None, ge=1)
    image_width: int | None = Field(default=None, ge=1)
    image_height: int | None = Field(default=None, ge=1)
    bbox: tuple[float, float, float, float] | None = None
    original_filename: str | None = Field(default=None, max_length=255)
    video_timestamp_sec: float | None = Field(default=None, ge=0)
    road_condition: Literal["Good", "Moderate", "Poor"]
    risk_level: Literal["low", "medium", "high"]
    recommended_speed_kmh: int | None = Field(default=None, ge=0)
    object_class: str = "pothole"
    status: str = "new"

    @model_validator(mode="after")
    def validate_gps_pair(self) -> "DetectionCreate":
        if (self.latitude is None) != (self.longitude is None):
            raise ValueError("latitude and longitude must be provided together")
        if self.latitude is None:
            if self.gps_timestamp is not None or self.gps_accuracy_m is not None:
                raise ValueError("GPS fields require both latitude and longitude")
        return self


class DetectionRecord(BaseModel):
    model_config = ConfigDict(extra="allow")


class GPSLocationCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    accuracy_m: float = Field(ge=0)
    timestamp: datetime | None = None
    source: Literal["Browser GPS", "Manually associated location"] = "Browser GPS"
    address_details: dict[str, str | None] | None = None
