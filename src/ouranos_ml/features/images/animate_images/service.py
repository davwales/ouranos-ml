import asyncio
from collections.abc import AsyncGenerator

from ouranos_ml.features.images import generation
from ouranos_ml.features.images.animate_images.schemas import AnimateImagesRequest
from ouranos_ml.features.images.generation import Animation, InitImage
from ouranos_ml.features.images.schemas import ImageGenerationEvent, ImageRequest, ImagesResponse, decode_image


async def handle(request: AnimateImagesRequest) -> ImagesResponse:
    """Animate the image and return the clip all at once."""
    return await generation.handle(*await asyncio.to_thread(_generation_inputs, request))


async def open_stream(request: AnimateImagesRequest) -> AsyncGenerator[ImageGenerationEvent]:
    """Start the animation eagerly, then return an iterator over its progress events (see ``generation.open_stream``)."""
    return await generation.open_stream(*await asyncio.to_thread(_generation_inputs, request))


def _generation_inputs(request: AnimateImagesRequest) -> tuple[ImageRequest, InitImage, Animation]:
    """The animation as the shared pipeline takes it: an untouched init image handed to a video model.

    At zero creativity SwarmUI skips the image model, so the image itself is the clip's first frame.
    """
    with decode_image(request.image) as image:
        width, height = image.size

    return (
        ImageRequest(
            prompt=request.prompt,
            negative_prompt=request.negative_prompt,
            seed=request.seed,
            save=request.save,
            previews=request.previews,
            stream=request.stream,
            params=request.params,
        ),
        InitImage(image=request.image, width=width, height=height, creativity=0),
        Animation(
            model=request.model,
            output_format=request.output_format,
            frames=request.frames,
            fps=request.fps,
            steps=request.steps,
            cfg_scale=request.cfg_scale,
        ),
    )
