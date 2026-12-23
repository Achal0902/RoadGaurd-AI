"""Detection analytics API routes."""

from fastapi import APIRouter

from backend.services import analytics_summary

router = APIRouter(prefix="/api/analytics", tags=["analytics"])


@router.get("/summary")
def get_analytics_summary() -> dict[str, object]:
    return analytics_summary()
