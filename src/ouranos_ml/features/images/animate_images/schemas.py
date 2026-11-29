"""Wire types for ``POST /images/animations``; the response and stream events are shared (``images/schemas.py``)."""

from typing import Any, Literal

from ouranos_ml.features.images.schemas import normalize_image
from ouranos_ml.shared.domain.core.base_schema import BaseSchema
from pydantic import Field, field_validator


class AnimateImagesRequest(BaseSchema):
    """Animate an image into a short clip, returned as an animated image.

    ``image`` is base64 or a data URL of a PNG, JPEG or WebP image and becomes the clip's first frame. ``model`` is
    an image-to-video model from ``GET /images/models``. ``prompt`` describes the motion. The clip keeps the image's
    aspect ratio at the model's standard resolution. ``frames``, ``fps``, ``steps`` and ``cfg_scale`` default to
    SwarmUI's choice for the model.
    """

    prompt: str = Field(min_length=1)
    image: str = Field(min_length=1)
    model: str = Field(min_length=1)
    frames: int | None = Field(default=None, ge=1, le=1000)
    fps: int | None = Field(default=None, ge=1, le=60)
    output_format: Literal["webp", "gif"] = "webp"
    negative_prompt: str | None = None
    steps: int | None = Field(default=None, ge=1, le=200)
    cfg_scale: float | None = Field(default=None, ge=1, le=100)
    seed: int | None = Field(default=None, ge=-1)
    save: bool = True
    previews: bool = False
    stream: bool = False
    params: dict[str, Any] | None = None

    @field_validator("image")
    @classmethod
    def _validate_image(cls, value: str) -> str:
        """Accept base64 or a data URL of a readable image, normalized to bare base64."""
        return normalize_image(value)
