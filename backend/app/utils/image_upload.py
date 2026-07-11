"""Shared validation for image uploads accepted by platform APIs."""

from __future__ import annotations

import io

from PIL import Image, UnidentifiedImageError


MAX_IMAGE_BYTES = 20 * 1024 * 1024


def validate_image_upload(content_type: str | None, file_bytes: bytes) -> str | None:
    """Return a user-safe validation message, or None for a valid image."""
    if not file_bytes:
        return "未收到图片文件。"
    if len(file_bytes) > MAX_IMAGE_BYTES:
        return f"图片文件超过 {MAX_IMAGE_BYTES // (1024 * 1024)} MB 限制。"
    if content_type and not content_type.startswith("image/"):
        return "仅支持图片文件上传。"
    try:
        with Image.open(io.BytesIO(file_bytes)) as image:
            image.verify()
    except (UnidentifiedImageError, OSError, ValueError):
        return "上传文件不是可解析的图片。"
    return None
