"""Evidence handling for AI-detection complaints."""

from __future__ import annotations

import os
from io import BytesIO
from pathlib import Path

from PIL import Image

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
MAX_MEDIA_BYTES = 50 * 1024 * 1024


def _media_root() -> Path:
    configured = os.getenv("POTHOLE_COMPLAINT_MEDIA_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parents[1] / "data" / "complaints"


def _normalized_image(image_bytes: bytes, label: str) -> Image.Image:
    if not isinstance(image_bytes, bytes):
        raise ValueError(f"{label} must be binary data.")
    if not image_bytes:
        raise ValueError(f"{label} is empty.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError(f"{label} must be 10 MB or smaller.")
    try:
        with Image.open(BytesIO(image_bytes)) as source:
            width, height = source.size
            if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                raise ValueError(f"{label} must not exceed 40 megapixels.")
            source.verify()
        with Image.open(BytesIO(image_bytes)) as source:
            return source.convert("RGB")
    except (OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise ValueError(f"{label} is not a supported, readable image.") from exc


def save_complaint_evidence(image_bytes: bytes, complaint_id: str) -> str:
    if not complaint_id:
        raise ValueError("A complaint ID is required to store evidence.")
    normalized = _normalized_image(image_bytes, "Annotated evidence")
    media_dir = _media_root() / complaint_id
    media_dir.mkdir(parents=True, exist_ok=True)
    destination = media_dir / "annotated.png"
    normalized.save(destination, format="PNG", optimize=True)
    return destination.as_posix()


def save_repair_evidence(image_bytes: bytes, complaint_id: str) -> str:
    if not complaint_id:
        raise ValueError("A complaint ID is required to store repair evidence.")
    normalized = _normalized_image(image_bytes, "After-repair evidence")
    media_dir = _media_root() / complaint_id
    media_dir.mkdir(parents=True, exist_ok=True)
    destination = media_dir / "after-repair.png"
    normalized.save(destination, format="PNG", optimize=True)
    return destination.as_posix()


def save_original_evidence(
    original_bytes: bytes | None,
    complaint_id: str,
    media_type: str = "image",
) -> str | None:
    if not original_bytes:
        return None
    if not complaint_id:
        raise ValueError("A complaint ID is required to store original evidence.")
    if not isinstance(original_bytes, bytes):
        raise ValueError("Original evidence must be binary data.")
    if len(original_bytes) > MAX_MEDIA_BYTES:
        return None

    media_dir = _media_root() / complaint_id
    media_dir.mkdir(parents=True, exist_ok=True)
    suffix = ".mp4" if media_type == "video" else ".png"
    destination = media_dir / f"original{suffix}"
    if suffix == ".png":
        _normalized_image(original_bytes, "Original evidence").save(
            destination, format="PNG", optimize=True
        )
    else:
        destination.write_bytes(original_bytes)
    return destination.as_posix()


def resolve_evidence_path(evidence_path: str | None) -> Path | None:
    if not evidence_path:
        return None
    candidate = Path(evidence_path)
    if candidate.is_absolute():
        return candidate if candidate.is_file() else None
    root = Path(__file__).resolve().parents[1]
    resolved = root / candidate
    return resolved if resolved.is_file() else None
