"""Factory functions for creating health check test data."""

from datetime import UTC, datetime

from ouranos_ml.features.health.check.schemas import (
    HealthCheck,
    HealthResponse,
    HealthStatus,
)


def make_health_check(
    *,
    status: HealthStatus = HealthStatus.HEALTHY,
    description: str = "Service is healthy",
    timestamp: datetime | None = None,
    data: dict | None = None,
) -> HealthCheck:
    """Create a HealthCheck with sensible defaults."""
    return HealthCheck(
        status=status,
        description=description,
        timestamp=timestamp if timestamp is not None else datetime.now(tz=UTC),
        data=data,
    )


def make_health_response(
    *,
    status: HealthStatus = HealthStatus.HEALTHY,
    checks: dict[str, HealthCheck] | None = None,
) -> HealthResponse:
    """Create a HealthResponse with sensible defaults."""
    return HealthResponse(
        status=status,
        checks=checks
        if checks is not None
        else {
            "llm": make_health_check(status=HealthStatus.HEALTHY, description="LLM backend is reachable"),
            "plutus": make_health_check(
                status=HealthStatus.HEALTHY,
                description="Plutus model is loaded",
                data={"model_name": "plutus-forecasting-v2", "sequence_length": 30},
            ),
        },
    )
