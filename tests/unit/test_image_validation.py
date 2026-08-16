from __future__ import annotations

import io

import pytest
from PIL import Image

from factoryvision.data.validation import ImageValidationError, safe_filename, validate_image_bytes


def test_safe_filename_strips_path() -> None:
    assert safe_filename("../../etc/passwd.png") == "passwd.png"


def test_path_traversal_rejected() -> None:
    with pytest.raises(ImageValidationError) as exc:
        safe_filename("..")
    assert exc.value.code == "unsafe_filename"


def test_rejects_unsupported_type() -> None:
    with pytest.raises(ImageValidationError) as exc:
        validate_image_bytes(b"not-an-image", "x.gif", "image/gif", 1000, 64)
    assert exc.value.code == "unsupported_type"


def test_rejects_oversized_bytes() -> None:
    with pytest.raises(ImageValidationError) as exc:
        validate_image_bytes(b"x" * 50, "a.png", "image/png", max_bytes=10, max_side=64)
    assert exc.value.code == "file_too_large"


def test_rejects_corrupt() -> None:
    with pytest.raises(ImageValidationError) as exc:
        validate_image_bytes(b"notpng", "a.png", "image/png", 1000, 64)
    assert exc.value.code == "corrupt_image"


def test_accepts_png(png_bytes: bytes) -> None:
    image, name = validate_image_bytes(png_bytes, "ok.png", "image/png", 1_000_000, 64)
    assert name == "ok.png"
    assert image.size == (32, 32)


def test_rejects_too_large_dims() -> None:
    img = Image.new("RGB", (80, 80), color=(1, 2, 3))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    with pytest.raises(ImageValidationError) as exc:
        validate_image_bytes(buf.getvalue(), "big.png", "image/png", 1_000_000, max_side=64)
    assert exc.value.code == "too_large_dims"
