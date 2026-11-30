"""Wire types for ``POST /images/edits``: an image request plus the image to edit, reference images and a mask."""

from typing import Self

from ouranos_ml.features.images.schemas import ImageRequest, decode_image, normalize_image
from pydantic import Field, field_validator, model_validator

# Flux.2 takes six images in all, counting the one being edited.
MAX_REFERENCE_IMAGES = 5


class EditImagesRequest(ImageRequest):
    """Edit an image: by instruction on an edit model, else by redrawing it (img2img) or a masked area (inpainting).

    On an edit model (Flux.2), ``prompt`` is an instruction such as "add a red scarf" and the model sees ``image``
    and up to five ``reference_images`` to take people, objects or styles from; the prompt names them by position
    ("image 1" is ``image``). Setting ``strength`` or ``mask`` asks for a redraw instead, where ``prompt`` describes
    the whole result: ``strength`` is how far to move away from the image (SwarmUI's init image creativity, default
    0.6), and only the masked area changes. Other models always redraw, and reject ``reference_images``.

    Images are base64 or data URLs of a PNG, JPEG or WebP image. In the mask, white marks the area to change and
    black the area to keep. A mask with transparent pixels follows OpenAI's convention instead: transparent marks
    the area to change. Without ``size``, the output keeps the image's aspect ratio at the model's standard
    resolution.
    """

    image: str = Field(min_length=1)
    reference_images: list[str] = Field(default_factory=list, max_length=MAX_REFERENCE_IMAGES)
    mask: str | None = None
    strength: float | None = Field(default=None, ge=0, le=1)

    @field_validator("image", "mask")
    @classmethod
    def _validate_image(cls, value: str | None) -> str | None:
        """Accept base64 or a data URL of a readable image, normalized to bare base64."""
        return None if value is None else normalize_image(value)

    @field_validator("reference_images")
    @classmethod
    def _validate_reference_images(cls, values: list[str]) -> list[str]:
        """Accept each reference the way ``image`` is accepted."""
        return [normalize_image(value) for value in values]

    @model_validator(mode="after")
    def _validate_references_fit_method(self) -> Self:
        """Only an instruction edit can use reference images, and a mask or strength asks for a redraw."""
        if self.reference_images and (self.mask is not None or self.strength is not None):
            raise ValueError("reference_images cannot be combined with mask or strength")
        return self

    @model_validator(mode="after")
    def _validate_mask_size(self) -> Self:
        """The mask has to line up with the image pixel for pixel."""
        if self.mask is not None:
            with decode_image(self.image) as image, decode_image(self.mask) as mask:
                if image.size != mask.size:
                    raise ValueError(f"mask is {mask.width}x{mask.height} but image is {image.width}x{image.height}")
        return self
