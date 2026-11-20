"""FastAPI dependencies shared by route modules."""

from services.detector import YoloDetector, get_detector


def detector_dependency() -> YoloDetector:
    """Provide the cached detector or surface a clear API startup error."""
    return get_detector()
