from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from ouranos_ml.features.images.animate_images.schemas import AnimateImagesRequest
from ouranos_ml.features.images.animate_images.service import handle, open_stream
from ouranos_ml.features.images.schemas import ImagesResponse
from ouranos_ml.shared.utils import sse_response


async def _animate_images(request: AnimateImagesRequest) -> ImagesResponse | StreamingResponse:
    """Animates an image, streamed as named SSE progress events (no ``[DONE]``) when ``stream`` is true."""
    if request.stream:
        return sse_response(await open_stream(request), named=True)
    return await handle(request)


def register(router: APIRouter) -> None:
    """Register animate-images endpoints on the provided router."""
    router.post(
        "/animations",
        response_model=None,
        responses={
            200: {
                "model": ImagesResponse,
                "description": "The clip as an animated image in JSON, or a stream of named SSE progress events (no `[DONE]`) when `stream` is true. The events are the same as `/images/generations`.",
                "content": {"text/event-stream": {"schema": {"type": "string"}}},
            }
        },
    )(_animate_images)
