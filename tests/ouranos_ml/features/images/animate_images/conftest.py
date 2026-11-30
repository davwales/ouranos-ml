"""Fixtures for the animate-images tests."""

import httpx
import pytest

from tests.ouranos_ml.shared.factories.images_factories import LLM_MODELS, use_llm_backend


@pytest.fixture(autouse=True)
def llm_backend(monkeypatch: pytest.MonkeyPatch) -> list[httpx.Request]:
    """Replace the LLM backend with a fake llama.cpp router and return the requests it receives.

    Autouse, because an animation unloads the backend's models: without it a test run would unload the models of
    whatever real backend is running on this machine.
    """
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/models":
            return httpx.Response(200, json={"data": LLM_MODELS})
        return httpx.Response(200, json={"success": True})

    use_llm_backend(monkeypatch, respond)
    return requests
