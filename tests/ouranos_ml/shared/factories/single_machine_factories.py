"""Fakes for single machine mode: the backends it unloads, and the mode itself."""

from collections.abc import Callable
from unittest.mock import MagicMock

import httpx
import pytest

from ouranos_ml.shared.single_machine import coordinator, model_unloading
from ouranos_ml.shared.single_machine.workload_lock import Workload

LLM_MODELS = [
    {"id": "chat", "status": {"value": "loaded"}},
    {"id": "small", "status": {"value": "sleeping"}},
    {"id": "idle", "status": {"value": "unloaded"}},
]


def use_llm_backend(monkeypatch: pytest.MonkeyPatch, respond: Callable[[httpx.Request], httpx.Response]) -> None:
    """Make the text model unloader's calls go to ``respond`` instead of the network."""
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        model_unloading.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(respond), **kwargs),
    )


def make_llama_router(models: list[dict] | None = None) -> tuple[Callable[[httpx.Request], httpx.Response], list]:
    """A fake llama.cpp router that drops a model one listing after its unload, and the requests it received."""
    statuses = {model["id"]: model["status"]["value"] for model in (LLM_MODELS if models is None else models)}
    unloading: set[str] = set()
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/models":
            listing = [{"id": model, "status": {"value": status}} for model, status in statuses.items()]
            for model in unloading:
                statuses[model] = "unloaded"
            unloading.clear()
            return httpx.Response(200, json={"data": listing})
        unloading.add(httpx.Response(200, content=request.content).json()["model"])
        return httpx.Response(200, json={"success": True})

    return respond, requests


def enable_single_machine_mode(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Turn the mode on with a fresh coordinator and fake unloaders, and return the log of what gets unloaded."""
    unloaded: list[str] = []

    def unloader(name: str) -> Callable[[], object]:
        async def unload() -> None:
            unloaded.append(name)

        return unload

    swarmui = unloader("swarmui")
    monkeypatch.setattr(coordinator, "get_settings", lambda: MagicMock(single_machine_mode=True))
    monkeypatch.setattr(coordinator, "_coordinator", coordinator._Coordinator())
    monkeypatch.setattr(
        coordinator,
        "_UNLOADERS",
        {Workload.TEXT: unloader("text"), Workload.IMAGE: swarmui, Workload.VIDEO: swarmui},
    )
    return unloaded
