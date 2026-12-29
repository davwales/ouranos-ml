"""Unloads the models each backend holds in GPU memory. Best effort: a failure is logged, never raised."""

import asyncio

import httpx
import structlog

from ouranos_ml.shared.domain.core.settings import get_settings
from ouranos_ml.shared.infra.clients.swarmui_client import get_swarmui_client
from ouranos_ml.shared.infra.swarmui.errors import SwarmUIError, SwarmUINotConfiguredError

logger = structlog.get_logger(__name__)

_LLM_TIMEOUT_SECONDS = 10.0
_LLM_POLL_SECONDS = 0.2


async def unload_text_models() -> None:
    """Unload the LLM backend's loaded models and wait for them to be gone. It reloads one on its next request.

    Only llama.cpp's router has these routes (at the server root, not under ``/v1``). On any other backend this
    logs a warning and changes nothing.
    """
    settings = get_settings()
    root = settings.llm_openai_base_url.rstrip("/").removesuffix("/v1")
    headers = {"Authorization": f"Bearer {settings.llm_api_key}"}
    try:
        async with (
            httpx.AsyncClient(base_url=root, headers=headers, timeout=_LLM_TIMEOUT_SECONDS) as client,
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
    """Ask SwarmUI to drop the image and video models its backends hold in VRAM. It reloads them when needed."""
    try:
        freed = await get_swarmui_client().call_shared("FreeBackendMemory")
    except SwarmUINotConfiguredError:
        return
    except SwarmUIError:
        logger.warning("swarmui model unload failed", exc_info=True)
        return

    logger.info("swarmui models unloaded", backend_count=freed.get("count", 0))
