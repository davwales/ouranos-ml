"""Tests for ouranos_ml.lifespan."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI

from ouranos_ml.lifespan import lifespan

LOAD = "ouranos_ml.lifespan.get_forecast_generator"
FINISH_INTERRUPTS = "ouranos_ml.lifespan.finish_interrupts"
CLOSE_SWARMUI = "ouranos_ml.lifespan.close_swarmui_client"
CLOSE_OPENAI = "ouranos_ml.lifespan.close_openai_client"


@pytest.mark.asyncio
async def test_lifespan_when_starting_should_load_default_plutus_model_before_serving():
    # Arrange
    with patch(LOAD) as load:
        # Act
        async with lifespan(FastAPI()):
            # Assert
            load.assert_called_once_with("plutus-forecasting-v2")


@pytest.mark.asyncio
async def test_lifespan_when_plutus_model_fails_to_load_should_log_and_still_start():
    # Arrange
    started = False

    # Act
    with patch(LOAD, side_effect=RuntimeError("corrupt artifact")), patch("ouranos_ml.lifespan.logger") as logger:
        async with lifespan(FastAPI()):
            started = True

    # Assert
    assert started
    logger.error.assert_called_once_with(
        "plutus model failed to load at startup", model="plutus-forecasting-v2", exc_info=True
    )


@pytest.mark.asyncio
async def test_lifespan_when_stopping_should_finish_interrupts_before_closing_clients():
    # Arrange
    calls = MagicMock()
    with (
        patch(LOAD),
        patch(FINISH_INTERRUPTS, AsyncMock(side_effect=lambda _: calls("interrupts"))) as finish_interrupts,
        patch(CLOSE_SWARMUI, AsyncMock(side_effect=lambda: calls("swarmui"))),
        patch(CLOSE_OPENAI, AsyncMock(side_effect=lambda: calls("openai"))),
    ):
        # Act
        async with lifespan(FastAPI()):
            finish_interrupts.assert_not_awaited()

    # Assert
    assert [call.args[0] for call in calls.call_args_list] == ["interrupts", "swarmui", "openai"]
