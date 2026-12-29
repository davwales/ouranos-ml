"""Tests for ouranos_ml.shared.disconnect."""

import asyncio

import pytest

from ouranos_ml.shared.disconnect import CancelOnDisconnectMiddleware

SCOPE = {"type": "http", "method": "POST", "path": "/work"}
BODY = {"type": "http.request", "body": b"{}", "more_body": False}
DISCONNECT = {"type": "http.disconnect"}


class _Client:
    """An ASGI client that sends the given messages, then stays connected until ``leave()``."""

    def __init__(self, *messages: dict) -> None:
        self._messages = list(messages)
        self._left = asyncio.Event()
        self.sent: list[dict] = []

    def leave(self) -> None:
        self._left.set()

    async def receive(self) -> dict:
        if self._messages:
            return self._messages.pop(0)
        await self._left.wait()
        return DISCONNECT

    async def send(self, message: dict) -> None:
        self.sent.append(message)


async def _read_body(receive) -> None:
    while (await receive()).get("more_body"):
        pass


@pytest.mark.asyncio
async def test_middleware_when_client_leaves_before_the_response_should_cancel_the_handler():
    # Arrange
    client = _Client(BODY)
    outcome = []

    async def app(scope, receive, send):
        await _read_body(receive)
        client.leave()
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            outcome.append("cancelled")
            raise

    # Act
    await CancelOnDisconnectMiddleware(app)(SCOPE, client.receive, client.send)

    # Assert
    assert outcome == ["cancelled"]
    assert client.sent[0]["status"] == 499
    assert asyncio.current_task().cancelling() == 0


@pytest.mark.asyncio
async def test_middleware_when_body_comes_in_parts_should_pass_every_part_on():
    # Arrange
    parts = [{"type": "http.request", "body": part, "more_body": more} for part, more in ((b"a", True), (b"b", False))]
    client = _Client(*parts)
    received = []

    async def app(scope, receive, send):
        received.extend([await receive(), await receive()])
        await send({"type": "http.response.start", "status": 200, "headers": []})

    # Act
    await CancelOnDisconnectMiddleware(app)(SCOPE, client.receive, client.send)

    # Assert
    assert received == parts
    assert client.sent[0]["status"] == 200


@pytest.mark.asyncio
async def test_middleware_when_client_leaves_after_the_response_started_should_not_cancel():
    # Arrange
    client = _Client(BODY)
    finished = []

    async def app(scope, receive, send):
        await _read_body(receive)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        client.leave()
        await asyncio.sleep(0.01)
        finished.append(True)

    # Act
    await CancelOnDisconnectMiddleware(app)(SCOPE, client.receive, client.send)

    # Assert
    assert finished == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("client_left", [False, True])
async def test_middleware_when_server_cancels_the_request_should_propagate(client_left):
    # Arrange
    client = _Client(BODY)
    waiting = asyncio.Event()

    async def app(scope, receive, send):
        await _read_body(receive)
        waiting.set()
        await asyncio.sleep(10)

    request = asyncio.create_task(CancelOnDisconnectMiddleware(app)(SCOPE, client.receive, client.send))
    await waiting.wait()
    if client_left:
        client.leave()

    # Act
    request.cancel()

    # Assert
    with pytest.raises(asyncio.CancelledError):
        await request
    assert client.sent == []


@pytest.mark.asyncio
async def test_middleware_when_handler_raises_should_propagate_the_error():
    # Arrange
    client = _Client(BODY)

    async def app(scope, receive, send):
        await _read_body(receive)
        raise RuntimeError("kaboom")

    # Act & Assert
    with pytest.raises(RuntimeError, match="kaboom"):
        await CancelOnDisconnectMiddleware(app)(SCOPE, client.receive, client.send)


@pytest.mark.asyncio
async def test_middleware_when_not_http_should_pass_through():
    # Arrange
    scopes = []

    async def app(scope, receive, send):
        scopes.append(scope)

    # Act
    await CancelOnDisconnectMiddleware(app)({"type": "lifespan"}, None, None)

    # Assert
    assert scopes == [{"type": "lifespan"}]
