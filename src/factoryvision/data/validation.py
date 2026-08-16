"""Upload / file validation. Rejects path traversal, bad MIME, oversized and corrupt images."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

from PIL import Image, UnidentifiedImageError

ALLOWED_MIME = {"image/png", "image/jpeg"}
ALLOWED_SUFFIX = {".png", ".jpg", ".jpeg"}


class ImageValidationError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def safe_filename(name: str) -> str:
    base = name.replace("\\", "/").split("/")[-1]
    if not base or base in {".", ".."}:
        raise ImageValidationError("unsafe_filename", "Filename is not allowed.")
    return base


def validate_image_bytes(
    data: bytes,
    filename: str,
    content_type: str | None,
    max_bytes: int,
    max_side: int,
) -> tuple[Image.Image, str]:
    if len(data) > max_bytes:
        raise ImageValidationError(
            "file_too_large",
            f"File exceeds max size of {max_bytes} bytes.",
        )
    safe = safe_filename(filename)
    suffix = "." + safe.rsplit(".", 1)[-1].lower() if "." in safe else ""
    if suffix not in ALLOWED_SUFFIX:
        raise ImageValidationError("unsupported_type", "Only PNG and JPEG images are accepted.")
    if content_type and content_type.split(";")[0].strip() not in ALLOWED_MIME:
        raise ImageValidationError("unsupported_mime", f"Unsupported content type: {content_type}")
    try:
        image = Image.open(BytesIO(data))
        image.load()
    except UnidentifiedImageError as exc:
        raise ImageValidationError("corrupt_image", "Image could not be decoded.") from exc
    except OSError as exc:
        raise ImageValidationError("corrupt_image", "Image could not be decoded.") from exc
    if image.mode not in {"RGB", "L", "RGBA"}:
        image = image.convert("RGB")
    elif image.mode == "RGBA":
        image = image.convert("RGB")
    elif image.mode == "L":
        image = image.convert("RGB")
    width, height = image.size
    if width < 8 or height < 8:
        raise ImageValidationError("too_small", "Image is smaller than 8x8.")
    if width > max_side or height > max_side:
        raise ImageValidationError(
            "too_large_dims",
            f"Image exceeds max dimension {max_side}px.",
        )
    return image, safe


@dataclass(frozen=True)
class UploadLimits:
    max_bytes: int = 5 * 1024 * 1024
    max_side: int = 1024
