"""ASGI middleware that requires the configured API key as a bearer token."""

import hmac

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

_AUTHORIZATION_HEADER = b"authorization"
_BEARER_PREFIX = b"bearer "


class ApiKeyMiddleware:
    """Pure ASGI middleware answering HTTP requests without ``Authorization: Bearer <api_key>`` with a 401.

    The 401 body is OpenAI-style, so OpenAI SDK clients report it as an authentication error. ``/health`` stays
    open for container and pantheon health checks.
    """

    EXCLUDED_PATHS: frozenset[str] = frozenset({"/health"})

    def __init__(self, app: ASGIApp, api_key: str) -> None:
        """Wrap the next ASGI application, requiring ``api_key`` on its HTTP requests."""
        self.app = app
        self._api_key = api_key.encode()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Pass the request on when it carries the key, otherwise answer with a 401."""
        if scope["type"] != "http" or scope["path"] in self.EXCLUDED_PATHS or self._is_authorized(scope):
            await self.app(scope, receive, send)
            return

        response = JSONResponse(
            status_code=401,
            content={
                "error": {
                    "message": "Missing or incorrect API key. Send it as 'Authorization: Bearer <key>'.",
                    "type": "invalid_request_error",
                    "code": "invalid_api_key",
                },
            },
            headers={"WWW-Authenticate": "Bearer"},
        )
        await response(scope, receive, send)

    def _is_authorized(self, scope: Scope) -> bool:
        for name, value in scope.get("headers", []):
            if name.lower() == _AUTHORIZATION_HEADER:
                if not value.lower().startswith(_BEARER_PREFIX):
                    return False
                return hmac.compare_digest(value[len(_BEARER_PREFIX) :].strip(), self._api_key)
        return False
