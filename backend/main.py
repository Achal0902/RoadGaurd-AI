"""FastAPI application entry point for RoadGuard AI."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from backend.routers.health import router as health_router
from backend.routers.gps import router as gps_router
from backend.routers.detections import router as detections_router
from backend.routers.map import router as map_router
from backend.routers.analytics import router as analytics_router
from backend.routers.reports import router as reports_router
from services.detector import DetectorError
from database.connection import initialize_database


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_database()
    yield


app = FastAPI(title="RoadGuard AI API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost",
        "http://127.0.0.1",
        "http://localhost:8501",
        "http://127.0.0.1:8501",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router)
app.include_router(gps_router)
app.include_router(detections_router)
app.include_router(map_router)
app.include_router(analytics_router)
app.include_router(reports_router)


@app.exception_handler(DetectorError)
async def detector_error_handler(
    request: Request, exc: DetectorError
) -> JSONResponse:
    """Return a stable service-unavailable response for detector failures."""
    return JSONResponse(
        status_code=503,
        content={"detail": str(exc)},
    )
