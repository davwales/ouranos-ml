import asyncio

import pytest

from ouranos_ml.shared.single_machine.workload_lock import Workload, WorkloadLock


async def _settle() -> None:
    """Let every task that can run do so."""
    for _ in range(5):
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_acquire_when_lock_is_free_should_not_wait():
    # Arrange
    lock = WorkloadLock()

    # Act
    waited = await lock.acquire(Workload.TEXT)

    # Assert
    assert waited is False


@pytest.mark.asyncio
async def test_acquire_when_same_workload_holds_should_share_the_lock():
    # Arrange
    lock = WorkloadLock()
    await lock.acquire(Workload.TEXT)

    # Act
    waited = await asyncio.wait_for(lock.acquire(Workload.TEXT), timeout=1)

    # Assert
    assert waited is False


@pytest.mark.asyncio
async def test_acquire_when_other_workload_holds_should_wait_for_every_holder_to_release():
    # Arrange
    lock = WorkloadLock()
    await lock.acquire(Workload.TEXT)
    await lock.acquire(Workload.TEXT)
    image = asyncio.create_task(lock.acquire(Workload.IMAGE))

    # Act
    await _settle()
    waiting_with_two_holders = not image.done()
    lock.release()
    await _settle()
    waiting_with_one_holder = not image.done()
    lock.release()

    # Assert
    assert waiting_with_two_holders
    assert waiting_with_one_holder
    assert await asyncio.wait_for(image, timeout=1) is True


@pytest.mark.asyncio
async def test_acquire_when_another_workload_is_waiting_should_queue_behind_it():
    # Arrange
    lock = WorkloadLock()
    order: list[str] = []

    async def run(name: str, workload: Workload) -> None:
        await lock.acquire(workload)
        order.append(name)

    await lock.acquire(Workload.TEXT)
    tasks = [asyncio.create_task(run("image", Workload.IMAGE))]
    await _settle()
    tasks.append(asyncio.create_task(run("late text", Workload.TEXT)))
    await _settle()

    # Act
    lock.release()
    await _settle()
    order_while_image_holds = list(order)
    lock.release()
    await asyncio.wait_for(asyncio.gather(*tasks), timeout=1)

    # Assert
    assert order_while_image_holds == ["image"]
    assert order == ["image", "late text"]


@pytest.mark.asyncio
async def test_release_when_waiters_share_a_workload_should_admit_them_together():
    # Arrange
    lock = WorkloadLock()
    await lock.acquire(Workload.TEXT)
    images = [asyncio.create_task(lock.acquire(Workload.IMAGE)) for _ in range(3)]
    await _settle()

    # Act
    lock.release()

    # Assert
    assert await asyncio.wait_for(asyncio.gather(*images), timeout=1) == [True, True, True]


@pytest.mark.asyncio
async def test_acquire_when_cancelled_while_waiting_should_let_the_requests_behind_it_in():
    # Arrange
    lock = WorkloadLock()
    await lock.acquire(Workload.TEXT)
    image = asyncio.create_task(lock.acquire(Workload.IMAGE))
    await _settle()
    text = asyncio.create_task(lock.acquire(Workload.TEXT))
    await _settle()

    # Act
    image.cancel()

    # Assert
    assert await asyncio.wait_for(text, timeout=1) is True
    with pytest.raises(asyncio.CancelledError):
        await image


@pytest.mark.asyncio
async def test_acquire_when_cancelled_as_it_is_admitted_should_hand_the_turn_back():
    # Arrange
    lock = WorkloadLock()
    await lock.acquire(Workload.TEXT)
    image = asyncio.create_task(lock.acquire(Workload.IMAGE))
    await _settle()

    # Act
    lock.release()
    image.cancel()
    with pytest.raises(asyncio.CancelledError):
        await image

    # Assert
    assert await asyncio.wait_for(lock.acquire(Workload.VIDEO), timeout=1) is False
