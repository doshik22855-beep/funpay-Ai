"""Image helpers for converting downloaded screenshots to multimodal data URLs."""

from __future__ import annotations

import base64

MAX_IMAGE_BYTES = 8 * 1024 * 1024


def detect_image_ext(data: bytes, content_type: str | None = None) -> str:
    """Detect image file extension from magic bytes or HTTP Content-Type."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    if content_type:
        ct = content_type.split(";")[0].strip().lower()
        if ct.startswith("image/"):
            subtype = ct.split("/", 1)[1]
            if subtype in {"png", "jpeg", "jpg", "webp", "gif"}:
                return "jpeg" if subtype == "jpg" else subtype
    return "jpeg"


def bytes_to_data_url(data: bytes, content_type: str | None = None) -> tuple[str, str]:
    """Return `(data_url, ext)` for an image payload."""
    ext = detect_image_ext(data, content_type)
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:image/{ext};base64,{b64}", ext
