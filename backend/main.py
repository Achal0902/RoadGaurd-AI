"""FastAPI application entry point for RoadGuard AI."""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from backend.routers.health import router as health_router
from services.detector import DetectorError

app = FastAPI(title="RoadGuard AI API", version="1.0.0")
app.include_router(health_router)


@app.exception_handler(DetectorError)
async def detector_error_handler(
    request: Request, exc: DetectorError
) -> JSONResponse:
    """Return a stable service-unavailable response for detector failures."""
    return JSONResponse(
        status_code=503,
        content={"detail": str(exc)},
    )
