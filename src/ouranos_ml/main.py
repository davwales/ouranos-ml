import importlib.metadata
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from ouranos_ml.features.chat.router import chat_router
from ouranos_ml.features.embeddings.router import embeddings_router
from ouranos_ml.features.health.router import health_router
from ouranos_ml.features.images.router import images_router
from ouranos_ml.features.models.router import models_router
from ouranos_ml.features.plutus.router import plutus_router
from ouranos_ml.features.responses.router import responses_router
from ouranos_ml.lifespan import lifespan
from ouranos_ml.shared.auth import ApiKeyMiddleware
from ouranos_ml.shared.domain.core.settings import get_settings
from ouranos_ml.shared.infra.openai.errors import register_openai_error_handler
from ouranos_ml.shared.infra.swarmui.errors import register_swarmui_error_handler
from ouranos_ml.shared.logging import RequestLoggingMiddleware, configure_logging

settings = get_settings()
# Configured at import so every entry point (main, dev, a bare `uvicorn ouranos_ml.main:app`, reload workers) logs alike.
configure_logging(settings)

app = FastAPI(
    title="Ouranos ML",
    version=importlib.metadata.version("ouranos-ml"),
    description="OpenAI-compatible LLM, embeddings, and image generation proxies, plus Plutus financial forecasting.",
    lifespan=lifespan,
)

# Added first, so it is innermost: its 401s are logged and get the request id and CORS headers, and CORS answers
# preflight requests (which carry no key) before they reach it.
if settings.api_key:
    app.add_middleware(ApiKeyMiddleware, api_key=settings.api_key)
# Added last, so CORS wraps request logging and its JSON 500s get CORS headers too.
app.add_middleware(RequestLoggingMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID"],
)
register_openai_error_handler(app)
register_swarmui_error_handler(app)

app.include_router(chat_router)
app.include_router(embeddings_router)
app.include_router(health_router)
app.include_router(images_router)
app.include_router(models_router)
app.include_router(plutus_router)
app.include_router(responses_router)


def main() -> None:
    """Main entry point for the Ouranos ML API."""
    uvicorn.run(app, host="0.0.0.0", port=settings.port, log_config=None, access_log=False)


def dev() -> None:
    """Development entry point: loopback-only server that reloads on source changes."""
    uvicorn.run(
        "ouranos_ml.main:app",
        host="127.0.0.1",
        port=settings.port,
        reload=True,
        reload_dirs=[str(Path(__file__).resolve().parent.parent)],
        log_config=None,
        access_log=False,
    )


if __name__ == "__main__":
    main()
