"""Tests for ouranos_ml.shared.auth.middleware."""

from collections.abc import AsyncGenerator

import pytest
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from httpx import ASGITransport, AsyncClient

from ouranos_ml.shared.auth import ApiKeyMiddleware
from ouranos_ml.shared.logging import RequestLoggingMiddleware

_API_KEY = "secret-key"


def _app() -> FastAPI:
    """Build an app with the same middleware order as ``ouranos_ml.main``."""
    app = FastAPI()
    app.add_middleware(ApiKeyMiddleware, api_key=_API_KEY)
    app.add_middleware(RequestLoggingMiddleware)
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    @app.post("/ping")
    async def ping() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


@pytest.fixture
async def client() -> AsyncGenerator[AsyncClient, None]:
    """Provide an httpx AsyncClient over the middleware test app."""
    async with AsyncClient(transport=ASGITransport(app=_app()), base_url="http://test") as client:
        yield client


@pytest.mark.asyncio
@pytest.mark.parametrize("authorization", [f"Bearer {_API_KEY}", f"bearer {_API_KEY}"], ids=["bearer", "lowercase"])
async def test_api_key_middleware_when_key_matches_should_pass_request_on(client: AsyncClient, authorization: str):
    # Act
    response = await client.post("/ping", headers={"Authorization": authorization})

    # Assert
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "headers",
    [{}, {"Authorization": "Bearer wrong"}, {"Authorization": _API_KEY}, {"Authorization": f"Basic {_API_KEY}"}],
    ids=["missing", "wrong-key", "no-scheme", "other-scheme"],
)
async def test_api_key_middleware_when_key_missing_or_wrong_should_return_openai_style_401(
    client: AsyncClient, headers: dict[str, str]
):
    # Act
    response = await client.post("/ping", headers=headers)

    # Assert
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["code"] == "invalid_api_key"
    assert _API_KEY not in error["message"]


@pytest.mark.asyncio
async def test_api_key_middleware_when_health_requested_without_key_should_pass_request_on(client: AsyncClient):
    # Act
    response = await client.get("/health")

    # Assert
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_api_key_middleware_when_rejecting_should_keep_request_id_and_cors_headers(client: AsyncClient):
    # Act
    response = await client.post("/ping", headers={"Origin": "http://app.test", "X-Request-ID": "abc"})

    # Assert
    assert response.status_code == 401
    assert response.headers["x-request-id"] == "abc"
    assert response.headers["access-control-allow-origin"] == "*"


@pytest.mark.asyncio
async def test_api_key_middleware_when_preflight_has_no_key_should_be_answered_by_cors(client: AsyncClient):
    # Act
    response = await client.options(
        "/ping",
        headers={
            "Origin": "http://app.test",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization",
        },
    )

    # Assert
    assert response.status_code == 200
    assert "authorization" in response.headers["access-control-allow-headers"].lower()
