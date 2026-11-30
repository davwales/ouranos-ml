import asyncio
from collections.abc import AsyncGenerator

import httpx
import structlog

from ouranos_ml.features.images import generation
from ouranos_ml.features.images.animate_images.schemas import AnimateImagesRequest
from ouranos_ml.features.images.generation import Animation, InitImage
from ouranos_ml.features.images.schemas import ImageGenerationEvent, ImageRequest, ImagesResponse, decode_image
from ouranos_ml.shared.domain.core.settings import get_settings

logger = structlog.get_logger(__name__)

_LLM_UNLOAD_TIMEOUT_SECONDS = 10.0


async def handle(request: AnimateImagesRequest) -> ImagesResponse:
    """Animate the image and return the clip all at once."""
    await _free_llm_memory()
    return await generation.handle(*await asyncio.to_thread(_generation_inputs, request))


async def open_stream(request: AnimateImagesRequest) -> AsyncGenerator[ImageGenerationEvent]:
    """Start the animation eagerly, then return an iterator over its progress events (see ``generation.open_stream``)."""
    await _free_llm_memory()
    return await generation.open_stream(*await asyncio.to_thread(_generation_inputs, request))


async def _free_llm_memory() -> None:
    """Unload the LLM backend's loaded models, so the video model has the GPU to itself.

    A video model needs nearly all of a consumer GPU, and the chat model that asked for the animation is still
    loaded when the request arrives; together they run out of memory at the final decode. The backend loads a model
    again on its next request. Only llama.cpp's router has these routes (at the server root, not under ``/v1``), and
    this is best effort: on any other backend, or any failure, the animation simply goes ahead.
    """
    root = get_settings().llm_openai_base_url.rstrip("/").removesuffix("/v1")
    try:
        async with httpx.AsyncClient(base_url=root, timeout=_LLM_UNLOAD_TIMEOUT_SECONDS) as client:
            listed = await client.get("/models")
            listed.raise_for_status()
            loaded = [
                model["id"]
                for model in listed.json().get("data", [])
                if isinstance(model.get("status"), dict) and model["status"].get("value") == "loaded"
            ]
            for model in loaded:
                (await client.post("/models/unload", json={"model": model})).raise_for_status()
    except (httpx.HTTPError, ValueError, KeyError, AttributeError, TypeError):
        logger.warning("llm unload before animation failed", exc_info=True)
        return

    if loaded:
        logger.info("llm models unloaded for animation", count=len(loaded))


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
