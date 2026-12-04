"""App lifespan: warm up at startup, release connections at shutdown."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI

from ouranos_ml.features.images.generation import finish_interrupts
from ouranos_ml.features.plutus.forecast.service import get_forecast_generator
from ouranos_ml.shared.domain.core.settings import get_settings
from ouranos_ml.shared.infra.clients.llm_client import close_openai_client
from ouranos_ml.shared.infra.clients.swarmui_client import close_swarmui_client

logger = structlog.get_logger(__name__)

_INTERRUPT_TIMEOUT_SECONDS = 5.0


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
    """Load the default Plutus model before serving; on shutdown, finish pending interrupts and close the clients."""
    await asyncio.to_thread(_load_plutus_model)
    yield
    # Requests cancelled by the shutdown have just scheduled their interrupts, which need the client still open.
    await finish_interrupts(_INTERRUPT_TIMEOUT_SECONDS)
    await close_swarmui_client()
    await close_openai_client()


def _load_plutus_model() -> None:
    """Load the default forecast model so the first request doesn't pay for it. A failure never blocks startup."""
    model_name = get_settings().plutus_forecast_model_name
    try:
        get_forecast_generator(model_name)
    except Exception:
        logger.error("plutus model failed to load at startup", model=model_name, exc_info=True)
