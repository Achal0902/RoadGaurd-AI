"""GPS map data API routes."""

from fastapi import APIRouter

from backend.services import map_potholes

router = APIRouter(prefix="/api/map", tags=["mapping"])


@router.get("/potholes")
def get_mappable_potholes() -> dict[str, object]:
    records = map_potholes()
    return {"count": len(records), "potholes": records}
