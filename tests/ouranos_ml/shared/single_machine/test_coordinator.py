import asyncio
from collections.abc import AsyncGenerator
from unittest.mock import MagicMock

import pytest

from ouranos_ml.shared.single_machine import Workload, coordinator, exclusive, exclusive_stream
from tests.ouranos_ml.shared.factories.single_machine_factories import enable_single_machine_mode


async def _numbers(closed: list[bool] | None = None) -> AsyncGenerator[int]:
    try:
        yield 1
        yield 2
    finally:
        if closed is not None:
            closed.append(True)


async def _open_numbers() -> AsyncGenerator[int]:
    return _numbers()


async def _is_free(workload: Workload) -> bool:
    """Whether another workload can take its turn right now."""
    try:
        async with asyncio.timeout(0.05), exclusive(workload):
            return True
    except TimeoutError:
        return False


@pytest.mark.asyncio
async def test_exclusive_when_mode_is_off_should_not_lock_or_unload(monkeypatch):
    # Arrange
    unloaded = enable_single_machine_mode(monkeypatch)
    monkeypatch.setattr(coordinator, "get_settings", lambda: MagicMock(single_machine_mode=False))

    # Act
    async with exclusive(Workload.TEXT), exclusive(Workload.IMAGE):
        stream = await exclusive_stream(Workload.VIDEO, _open_numbers)

    # Assert
    assert [number async for number in stream] == [1, 2]
    assert unloaded == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("workload", "expected"),
    [(Workload.TEXT, ["swarmui"]), (Workload.IMAGE, ["text", "swarmui"]), (Workload.VIDEO, ["text", "swarmui"])],
)
async def test_exclusive_when_first_operation_should_unload_every_other_workload(monkeypatch, workload, expected):
    # Arrange
    unloaded = enable_single_machine_mode(monkeypatch)

    # Act
    async with exclusive(workload):
        pass

    # Assert
    assert unloaded == expected


@pytest.mark.asyncio
async def test_exclusive_when_workload_changes_should_unload_only_the_previous_one(monkeypatch):
    # Arrange
    unloaded = enable_single_machine_mode(monkeypatch)
    async with exclusive(Workload.TEXT):
        pass
    unloaded.clear()

    # Act
    for workload in (Workload.TEXT, Workload.IMAGE, Workload.IMAGE, Workload.VIDEO, Workload.TEXT):
        async with exclusive(workload):
            unloaded.append(f"run {workload}")

    # Assert
    assert unloaded == [
        "run text",
        "text",
        "run image",
        "run image",
        "swarmui",
        "run video",
        "swarmui",
        "run text",
    ]


@pytest.mark.asyncio
async def test_exclusive_when_same_workload_runs_concurrently_should_unload_once(monkeypatch):
    # Arrange
    unloaded = enable_single_machine_mode(monkeypatch)
    inside = 0

    async def run() -> None:
        nonlocal inside
        async with exclusive(Workload.TEXT):
            inside += 1
            await asyncio.sleep(0.01)

    # Act
    await asyncio.gather(run(), run(), run())

    # Assert
    assert inside == 3
    assert unloaded == ["swarmui"]


@pytest.mark.asyncio
async def test_exclusive_when_another_workload_is_running_should_wait_for_it_before_unloading(monkeypatch):
    # Arrange
    unloaded = enable_single_machine_mode(monkeypatch)
    events: list[str] = []

    async def generate_image() -> None:
        async with exclusive(Workload.IMAGE):
            events.append("image started")

    # Act
    async with exclusive(Workload.TEXT):
        unloaded.clear()
        image = asyncio.create_task(generate_image())
        await asyncio.sleep(0.01)
        events.append("text finished")
    await asyncio.wait_for(image, timeout=1)

    # Assert
    assert events == ["text finished", "image started"]
    assert unloaded == ["text"]


@pytest.mark.asyncio
async def test_exclusive_when_body_raises_should_release_the_lock(monkeypatch):
    # Arrange
    enable_single_machine_mode(monkeypatch)

    # Act
    with pytest.raises(RuntimeError):
        async with exclusive(Workload.TEXT):
            raise RuntimeError("boom")

    # Assert
    assert await _is_free(Workload.IMAGE)


@pytest.mark.asyncio
async def test_exclusive_when_cancelled_while_unloading_should_release_and_unload_again_next_time(monkeypatch):
    # Arrange
    unloaded = enable_single_machine_mode(monkeypatch)
    started = asyncio.Event()

    async def hang() -> None:
        if not started.is_set():
            started.set()
            await asyncio.Event().wait()
        unloaded.append("swarmui")

    async def use_text() -> None:
        async with exclusive(Workload.TEXT):
            pass

    monkeypatch.setitem(coordinator._UNLOADERS, Workload.IMAGE, hang)
    monkeypatch.setitem(coordinator._UNLOADERS, Workload.VIDEO, hang)
    task = asyncio.create_task(use_text())
    await started.wait()

    # Act
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # Assert
    assert await _is_free(Workload.IMAGE)
    assert unloaded == ["text", "swarmui"]


@pytest.mark.asyncio
async def test_exclusive_stream_when_stream_is_open_should_hold_the_lock_until_it_is_exhausted(monkeypatch):
    # Arrange
    enable_single_machine_mode(monkeypatch)
    stream = await exclusive_stream(Workload.TEXT, _open_numbers)

    # Act
    held_while_open = not await _is_free(Workload.IMAGE)
    numbers = [number async for number in stream]

    # Assert
    assert held_while_open
    assert numbers == [1, 2]
    assert await _is_free(Workload.IMAGE)


@pytest.mark.asyncio
async def test_exclusive_stream_when_closed_before_it_starts_should_release_the_lock_and_close_the_stream(monkeypatch):
    # Arrange
    enable_single_machine_mode(monkeypatch)
    closed: list[bool] = []

    async def open_numbers() -> AsyncGenerator[int]:
        return _numbers(closed)

    stream = await exclusive_stream(Workload.TEXT, open_numbers)

    # Act
    await stream.aclose()
    await stream.aclose()

    # Assert
    assert await _is_free(Workload.IMAGE)


@pytest.mark.asyncio
async def test_exclusive_stream_when_closed_part_way_should_release_the_lock_and_close_the_stream(monkeypatch):
    # Arrange
    enable_single_machine_mode(monkeypatch)
    closed: list[bool] = []

    async def open_numbers() -> AsyncGenerator[int]:
        return _numbers(closed)

    stream = await exclusive_stream(Workload.TEXT, open_numbers)

    # Act
    first = await anext(stream)
    await stream.aclose()

    # Assert
    assert first == 1
    assert closed == [True]
    assert await _is_free(Workload.IMAGE)


@pytest.mark.asyncio
async def test_exclusive_stream_when_opening_fails_should_release_the_lock(monkeypatch):
    # Arrange
    enable_single_machine_mode(monkeypatch)

    async def fail() -> AsyncGenerator[int]:
        raise RuntimeError("upstream down")

    # Act
    with pytest.raises(RuntimeError):
        await exclusive_stream(Workload.TEXT, fail)

    # Assert
    assert await _is_free(Workload.IMAGE)


@pytest.mark.asyncio
async def test_exclusive_stream_when_stream_fails_should_release_the_lock(monkeypatch):
    # Arrange
    enable_single_machine_mode(monkeypatch)

    async def failing() -> AsyncGenerator[int]:
        yield 1
        raise RuntimeError("mid-stream")

    async def open_failing() -> AsyncGenerator[int]:
        return failing()

    stream = await exclusive_stream(Workload.TEXT, open_failing)

    # Act
    with pytest.raises(RuntimeError):
        [number async for number in stream]

    # Assert
    assert await _is_free(Workload.IMAGE)


@pytest.mark.asyncio
async def test_exclusive_stream_when_exception_is_thrown_in_should_release_the_lock(monkeypatch):
    # Arrange
    enable_single_machine_mode(monkeypatch)
    stream = await exclusive_stream(Workload.TEXT, _open_numbers)
    await anext(stream)

    # Act
    with pytest.raises(RuntimeError):
        await stream.athrow(RuntimeError("stop"))

    # Assert
    assert await _is_free(Workload.IMAGE)
