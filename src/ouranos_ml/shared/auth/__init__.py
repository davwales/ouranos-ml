"""Optional API key authentication for the service's own endpoints."""

from ouranos_ml.shared.auth.middleware import ApiKeyMiddleware

__all__ = ["ApiKeyMiddleware"]
