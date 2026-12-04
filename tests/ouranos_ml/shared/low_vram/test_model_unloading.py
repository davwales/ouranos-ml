from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from ouranos_ml.shared.infra.swarmui.errors import SwarmUIError, SwarmUINotConfiguredError
from ouranos_ml.shared.low_vram import model_unloading
from ouranos_ml.shared.low_vram.model_unloading import unload_swarmui_models, unload_text_models
from tests.ouranos_ml.shared.factories.low_vram_factories import LLM_MODELS, make_llama_router, use_llm_backend

GET_CLIENT = "ouranos_ml.shared.low_vram.model_unloading.get_swarmui_client"


@pytest.fixture(autouse=True)
def fast_polling(monkeypatch):
    monkeypatch.setattr(model_unloading, "_LLM_POLL_SECONDS", 0)


@pytest.mark.asyncio
async def test_unload_text_models_when_a_model_is_loaded_should_unload_only_it_and_wait_until_it_is_gone(monkeypatch):
    # Arrange
    respond, requests = make_llama_router()
    use_llm_backend(monkeypatch, respond)

    # Act
    await unload_text_models()

    # Assert
    assert [(request.method, str(request.url)) for request in requests] == [
        ("GET", "http://localhost:11434/models"),
        ("POST", "http://localhost:11434/models/unload"),
        ("GET", "http://localhost:11434/models"),
        ("GET", "http://localhost:11434/models"),
    ]
    assert requests[1].content == b'{"model":"chat"}'
    assert {request.headers["authorization"] for request in requests} == {"Bearer ouranos_ml"}


@pytest.mark.asyncio
async def test_unload_text_models_when_nothing_is_loaded_should_only_list(monkeypatch):
    # Arrange
    respond, requests = make_llama_router([{"id": "idle", "status": {"value": "unloaded"}}])
    use_llm_backend(monkeypatch, respond)

    # Act
    await unload_text_models()

    # Assert
    assert [request.url.path for request in requests] == ["/models"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "respond",
    [
        lambda request: httpx.Response(404, json={"error": "not found"}),
        lambda request: httpx.Response(200, json={"models": []}),
        lambda request: httpx.Response(200, json={"data": [{"id": "chat"}]}),
        lambda request: httpx.Response(200, text="not json"),
        lambda request: (_ for _ in ()).throw(httpx.ConnectError("refused")),
    ],
    ids=["no-route", "other-shape", "no-status", "not-json", "unreachable"],
)
async def test_unload_text_models_when_backend_cannot_unload_should_not_raise(monkeypatch, respond):
    # Arrange
    use_llm_backend(monkeypatch, respond)

    # Act & Assert
    await unload_text_models()


@pytest.mark.asyncio
async def test_unload_text_models_when_unload_is_refused_should_not_raise(monkeypatch):
    # Arrange
    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/models":
            return httpx.Response(200, json={"data": LLM_MODELS})
        return httpx.Response(400, json={"error": {"message": "model is not running"}})

    use_llm_backend(monkeypatch, respond)

    # Act & Assert
    await unload_text_models()


@pytest.mark.asyncio
async def test_unload_text_models_when_model_never_unloads_should_give_up_after_the_timeout(monkeypatch):
    # Arrange
    monkeypatch.setattr(model_unloading, "_LLM_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(model_unloading, "_LLM_POLL_SECONDS", 0.01)
    use_llm_backend(monkeypatch, lambda request: httpx.Response(200, json={"data": LLM_MODELS}))

    # Act & Assert
    await unload_text_models()


@pytest.mark.asyncio
async def test_unload_swarmui_models_when_configured_should_free_backend_memory():
    # Arrange
    client = MagicMock()
    client.call_shared = AsyncMock(return_value={"result": True, "count": 1})

    # Act
    with patch(GET_CLIENT, return_value=client):
        await unload_swarmui_models()

    # Assert
    client.call_shared.assert_awaited_once_with("FreeBackendMemory")


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [SwarmUINotConfiguredError("unset"), SwarmUIError("boom")])
async def test_unload_swarmui_models_when_swarmui_fails_should_not_raise(error):
    # Act & Assert
    with patch(GET_CLIENT, side_effect=error):
        await unload_swarmui_models()
