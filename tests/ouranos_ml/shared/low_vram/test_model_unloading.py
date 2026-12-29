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
    monkeypatch.setattr(model_unloading, "_COMFY_POLL_SECONDS", 0)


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


def _comfy_client(free_mib: list[int], *, queue: list[int] | None = None) -> tuple[MagicMock, list[str]]:
    """A SwarmUI client whose free VRAM and queue length follow the given readings, and the log of its calls."""
    calls: list[str] = []
    free, remaining = iter(free_mib), iter(queue or [0])

    async def comfy(route: str) -> dict:
        calls.append(route)
        if route == "prompt":
            return {"exec_info": {"queue_remaining": next(remaining)}}
        return {"devices": [{"vram_free": next(free) * 1024**2}]}

    async def call_shared(route: str) -> dict:
        calls.append(route)
        return {"result": True, "count": 1}

    client = MagicMock()
    client.comfy = comfy
    client.call_shared = call_shared
    return client, calls


@pytest.mark.asyncio
async def test_unload_swarmui_models_when_memory_comes_free_later_should_wait_until_it_settles():
    # Arrange
    client, calls = _comfy_client([1200, 1200, 1210, 5000, 9600, 9700])

    # Act
    with patch(GET_CLIENT, return_value=client):
        await unload_swarmui_models()

    # Assert
    assert calls == ["system_stats", "FreeBackendMemory", "prompt", *["system_stats"] * 5]


@pytest.mark.asyncio
async def test_unload_swarmui_models_when_a_generation_is_still_running_should_wait_for_it_first():
    # Arrange
    client, calls = _comfy_client([1200, 9600, 9600], queue=[1, 1, 0])

    # Act
    with patch(GET_CLIENT, return_value=client):
        await unload_swarmui_models()

    # Assert
    assert calls == ["system_stats", "FreeBackendMemory", *["prompt"] * 3, *["system_stats"] * 2]


@pytest.mark.asyncio
async def test_unload_swarmui_models_when_nothing_was_loaded_should_stop_waiting_for_a_release(monkeypatch):
    # Arrange
    monkeypatch.setattr(model_unloading, "_COMFY_RELEASE_START_SECONDS", 0)
    client, calls = _comfy_client([9600, 9590])

    # Act
    with patch(GET_CLIENT, return_value=client):
        await unload_swarmui_models()

    # Assert
    assert calls == ["system_stats", "FreeBackendMemory", "prompt", "system_stats"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stats",
    [SwarmUIError("SwarmUI returned 401 for ComfyBackendDirect/system_stats"), {"devices": []}, {}],
    ids=["refused", "no-device", "other-shape"],
)
async def test_unload_swarmui_models_when_free_memory_is_unknown_should_still_free_it(stats):
    # Arrange
    client = MagicMock()
    client.comfy = AsyncMock(side_effect=[stats])
    client.call_shared = AsyncMock(return_value={"result": True, "count": 1})

    # Act
    with patch(GET_CLIENT, return_value=client):
        await unload_swarmui_models()

    # Assert
    client.call_shared.assert_awaited_once_with("FreeBackendMemory")


@pytest.mark.asyncio
async def test_unload_swarmui_models_when_queue_never_empties_should_give_up_after_the_timeout(monkeypatch):
    # Arrange
    monkeypatch.setattr(model_unloading, "_COMFY_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(model_unloading, "_COMFY_POLL_SECONDS", 0.01)
    client, _ = _comfy_client([1200], queue=[1] * 100)

    # Act & Assert
    with patch(GET_CLIENT, return_value=client):
        await unload_swarmui_models()


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [SwarmUINotConfiguredError("unset"), SwarmUIError("boom")])
async def test_unload_swarmui_models_when_swarmui_fails_should_not_raise(error):
    # Act & Assert
    with patch(GET_CLIENT, side_effect=error):
        await unload_swarmui_models()
