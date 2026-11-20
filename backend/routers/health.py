"""Health-check endpoints."""

from fastapi import APIRouter, Depends, HTTPException, status

from backend.dependencies import detector_dependency
from services.detector import YoloDetector

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health")
def health(detector: YoloDetector = Depends(detector_dependency)) -> dict[str, object]:
    """Report API and model readiness."""
    if not detector.model_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="YOLO model weights are unavailable.",
        )
    return {
        "status": "ok",
        "model_loaded": True,
        "model_path": str(detector.model_path),
    }
