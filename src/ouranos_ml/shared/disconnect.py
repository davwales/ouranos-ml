"""ASGI middleware that stops working on a request once its client has gone."""

import asyncio

from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

# nginx's code for a client that closed the request. Nobody receives it, but the request log and the span record it.
_CLIENT_CLOSED_REQUEST = 499


class CancelOnDisconnectMiddleware:
    """Cancels the handler when the client disconnects before the response has started.

    Starlette only notices a disconnect while it streams. Without this, a JSON request (or a stream still waiting to
    open) runs to the end after its client has gone, holding the GPU and its low VRAM turn. Cancelling it closes the
    upstream connection, which makes the LLM backend stop, and interrupts a SwarmUI generation. Once the response has
    started, disconnects are left to Starlette.

    It watches from the end of the request body, so it does nothing for requests whose body is never read (the GETs).
    """

    def __init__(self, app: ASGIApp) -> None:
        """Wrap the next ASGI application in the stack."""
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Run the request, watching for a disconnect from the end of its body to the start of its response."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        handler = asyncio.current_task()
        assert handler is not None
        watcher: asyncio.Task[None] | None = None
        disconnected = False

        async def cancel_on_disconnect() -> None:
            nonlocal disconnected
            while (await receive())["type"] != "http.disconnect":
                pass
            disconnected = True
            handler.cancel()

        async def receive_wrapper() -> Message:
            nonlocal watcher
            message = await receive()
            if watcher is None and message["type"] == "http.request" and not message.get("more_body", False):
                watcher = asyncio.create_task(cancel_on_disconnect())
            return message

        async def send_wrapper(message: Message) -> None:
            if watcher is not None and not disconnected:
                watcher.cancel()
            await send(message)

        try:
            await self.app(scope, receive_wrapper, send_wrapper)
        except asyncio.CancelledError:
            # A shutdown cancels the handler too, and that has to carry on.
            if not disconnected or handler.uncancel() > 0:
                raise
            await Response(status_code=_CLIENT_CLOSED_REQUEST)(scope, receive, send)
        finally:
            if watcher is not None:
                watcher.cancel()
