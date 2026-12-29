"""Unloads the models each backend holds in GPU memory. Best effort: a failure is logged, never raised."""

import asyncio

import httpx
import structlog

from ouranos_ml.shared.domain.core.settings import get_settings
from ouranos_ml.shared.infra.clients.swarmui_client import SwarmUIClient, get_swarmui_client
from ouranos_ml.shared.infra.swarmui.errors import SwarmUIError, SwarmUINotConfiguredError

logger = structlog.get_logger(__name__)

_LLM_TIMEOUT_SECONDS = 10.0
_LLM_POLL_SECONDS = 0.2

_COMFY_TIMEOUT_SECONDS = 30.0
_COMFY_POLL_SECONDS = 0.25
# ComfyUI starts releasing within a second. When nothing has come free after this long, it had no model loaded.
_COMFY_RELEASE_START_SECONDS = 3.0
# Free VRAM moves a little all the time, as other programs share the GPU. A model is far larger than this.
_VRAM_NOISE_BYTES = 256 * 1024**2


async def unload_text_models() -> None:
    """Unload the LLM backend's loaded models and wait for them to be gone. It reloads one on its next request.

    Only llama.cpp's router has these routes (at the server root, not under ``/v1``). On any other backend this
    logs a warning and changes nothing.
    """
    root = get_settings().llm_openai_base_url.rstrip("/").removesuffix("/v1")
    try:
        async with (
            httpx.AsyncClient(base_url=root, timeout=_LLM_TIMEOUT_SECONDS) as client,
            asyncio.timeout(_LLM_TIMEOUT_SECONDS),
        ):
            unloading = await _loaded_text_models(client)
            for model in unloading:
                (await client.post("/models/unload", json={"model": model})).raise_for_status()
            # The router answers before the model is gone, and the next model must not load beside it.
            remaining = unloading
            while remaining:
                await asyncio.sleep(_LLM_POLL_SECONDS)
                remaining = unloading & await _loaded_text_models(client)
    except (httpx.HTTPError, TimeoutError, ValueError, KeyError, AttributeError, TypeError):
        logger.warning("text model unload failed", exc_info=True)
        return

    if unloading:
        logger.info("text models unloaded", count=len(unloading))


async def _loaded_text_models(client: httpx.AsyncClient) -> set[str]:
    """The ids of the models the llama.cpp router reports as loaded."""
    listed = await client.get("/models")
    listed.raise_for_status()
    return {
        model["id"]
        for model in listed.json().get("data", [])
        if isinstance(model.get("status"), dict) and model["status"].get("value") == "loaded"
    }


async def unload_swarmui_models() -> None:
    """Make SwarmUI drop the image and video models it holds in VRAM, and wait for the memory to come free.

    SwarmUI reloads a model when it needs it.
    """
    try:
        client = get_swarmui_client()
        free_before = await _free_vram(client)
        freed = await client.call_shared("FreeBackendMemory")
        async with asyncio.timeout(_COMFY_TIMEOUT_SECONDS):
            await _wait_for_release(client, free_before)
    except SwarmUINotConfiguredError:
        return
    except (SwarmUIError, TimeoutError):
        logger.warning("swarmui model unload failed", exc_info=True)
        return

    logger.info("swarmui models unloaded", backend_count=freed.get("count", 0))


async def _wait_for_release(client: SwarmUIClient, free_before: int | None) -> None:
    """Wait until ComfyUI has given its models' memory back.

    SwarmUI answers at once, but ComfyUI only unloads when its worker is next idle, which takes about a second, or
    longer when an interrupted generation still has to finish its step. An LLM that loads before that finds the GPU
    full and fails.
    """
    if free_before is None:
        return
    while (await client.comfy("prompt")).get("exec_info", {}).get("queue_remaining"):
        await asyncio.sleep(_COMFY_POLL_SECONDS)

    started_by = asyncio.get_running_loop().time() + _COMFY_RELEASE_START_SECONDS
    previous = free_before
    while True:
        await asyncio.sleep(_COMFY_POLL_SECONDS)
        free = await _free_vram(client)
        if free is None:
            return
        released = free - free_before > _VRAM_NOISE_BYTES
        if released and free - previous < _VRAM_NOISE_BYTES:
            return
        if not released and asyncio.get_running_loop().time() > started_by:
            return
        previous = free


async def _free_vram(client: SwarmUIClient) -> int | None:
    """Free VRAM in bytes on ComfyUI's GPU, or ``None`` when SwarmUI won't say (e.g. its backend isn't ComfyUI)."""
    try:
        return int((await client.comfy("system_stats"))["devices"][0]["vram_free"])
    except (SwarmUIError, KeyError, IndexError, TypeError, ValueError):
        logger.warning("swarmui vram unknown, not waiting for its release", exc_info=True)
        return None
