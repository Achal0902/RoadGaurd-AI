"""Detection creation and retrieval API routes."""

from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, Query, status

from backend.schemas import DetectionCreate
from backend.services import detection_history, get_detection_by_id
from database.repository import DatabaseValidationError, insert_detection

router = APIRouter(prefix="/api", tags=["detections"])


@router.get("/detections")
def list_detection_records(
    limit: int = Query(default=100, ge=1, le=10000),
    severity: str | None = Query(default=None, pattern="^(Minor|Moderate|Severe)$"),
    source: str | None = Query(default=None, pattern="^(Image|Video|Webcam)$"),
    session_id: str | None = None,
    gps_available: bool | None = None,
    detection_id: str | None = None,
) -> dict[str, object]:
    records = detection_history(
        limit=limit,
        severity=severity,
        source=source,
        session_id=session_id,
        gps_available=gps_available,
        detection_id=detection_id,
    )
    return {"count": len(records), "detections": records}


@router.post("/detections", status_code=status.HTTP_201_CREATED)
def create_detection(payload: DetectionCreate) -> dict[str, object]:
    event = payload.model_dump(mode="json")
    event["timestamp"] = (
        payload.timestamp.isoformat()
        if payload.timestamp
        else datetime.now(timezone.utc).isoformat()
    )
    event["gps_timestamp"] = (
        payload.gps_timestamp.isoformat()
        if payload.gps_timestamp
        else None
    )
    event["bbox"] = payload.bbox
    try:
        record = insert_detection(event)
    except (DatabaseValidationError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "detection_id": record.detection_id,
        "status": "created",
    }


@router.get("/detections/history")
def get_detection_history(
    limit: int = Query(default=100, ge=1, le=10000),
    severity: str | None = Query(default=None, pattern="^(Minor|Moderate|Severe)$"),
    source: str | None = Query(default=None, pattern="^(Image|Video|Webcam)$"),
    session_id: str | None = None,
    gps_available: bool | None = None,
) -> dict[str, object]:
    records = detection_history(
        limit=limit,
        severity=severity,
        source=source,
        session_id=session_id,
        gps_available=gps_available,
    )
    return {"count": len(records), "history": records}


@router.get("/detections/{detection_id}")
def get_detection_record(detection_id: str) -> dict[str, object]:
    record = get_detection_by_id(detection_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Detection record not found.",
        )
    return record
