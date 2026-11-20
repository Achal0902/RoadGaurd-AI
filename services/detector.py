"""Reusable YOLO model loading and inference helpers."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

from app.detection import Detection


class DetectorError(RuntimeError):
    """Raised when the YOLO detector cannot be initialized or used."""


def resolve_model_path() -> Path:
    """Return the project model path without loading the model."""
    project_root = Path(__file__).resolve().parents[1]
    candidates = (
        project_root / "best.pt",
        project_root / "app" / "best.pt",
        Path.cwd() / "best.pt",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    searched = ", ".join(str(candidate) for candidate in candidates)
    raise DetectorError(f"YOLO model weights were not found. Searched: {searched}")


class YoloDetector:
    """Own one loaded YOLO model and expose shared inference operations."""

    def __init__(self, model_path: Path | None = None) -> None:
        path = model_path or resolve_model_path()
        try:
            from ultralytics import YOLO

            self.model_path = path
            self.model = YOLO(str(path))
        except ImportError as exc:
            raise DetectorError(
                "Ultralytics is required to load the YOLO model."
            ) from exc
        except Exception as exc:
            raise DetectorError(f"Could not load YOLO model from {path}.") from exc

    def predict(self, frame: Any, confidence: float) -> Any:
        """Run inference using the same parameters as the existing app."""
        try:
            return self.model.predict(frame, conf=confidence, verbose=False)
        except Exception as exc:
            raise DetectorError("YOLO inference failed.") from exc

    @staticmethod
    def boxes_to_detections(
        boxes: Iterable[Any], frame_height: int, frame_width: int
    ) -> list[Detection]:
        """Convert Ultralytics boxes into the shared Detection data model."""
        detections: list[Detection] = []
        try:
            for box in boxes:
                xyxy = box.xyxy[0].cpu().numpy()
                confidence = float(box.conf[0].cpu().numpy())
                x1, y1, x2, y2 = map(float, xyxy)
                detections.append(
                    Detection(
                        bbox=(x1, y1, x2, y2),
                        confidence=confidence,
                        frame_width=frame_width,
                        frame_height=frame_height,
                    )
                )
        except (AttributeError, IndexError, TypeError, ValueError) as exc:
            raise DetectorError("YOLO returned boxes in an unsupported format.") from exc
        return detections


@lru_cache(maxsize=1)
def get_detector() -> YoloDetector:
    """Return the process-wide detector instance."""
    return YoloDetector()
