"""Single machine mode: text, image and video models take turns on a GPU that cannot hold them together.

With ``SINGLE_MACHINE_MODE`` on, every operation that runs a model does so inside ``exclusive`` or
``exclusive_stream``, naming its ``Workload``. That does two things:

1. It holds the ``WorkloadLock``, so operations of the same workload run together and other workloads wait until
   they have all finished. A model is therefore never unloaded while a request is using it.
2. On the first operation after a change of workload, it unloads the models the other workloads left behind, before
   the new model loads.

With the mode off, both are plain pass-throughs.
"""

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from types import TracebackType

import structlog

from ouranos_ml.shared.domain.core.settings import get_settings
from ouranos_ml.shared.single_machine.model_unloading import unload_swarmui_models, unload_text_models
from ouranos_ml.shared.single_machine.workload_lock import Workload, WorkloadLock

logger = structlog.get_logger(__name__)

# What frees each workload's memory. SwarmUI holds the image and the video models, so they share one.
_UNLOADERS: dict[Workload, Callable[[], Awaitable[None]]] = {
    Workload.TEXT: unload_text_models,
    Workload.IMAGE: unload_swarmui_models,
    Workload.VIDEO: unload_swarmui_models,
}


class _Coordinator:
    """The lock, plus which workload's models are on the GPU now."""

    def __init__(self) -> None:
        self._lock = WorkloadLock()
        self._switching = asyncio.Lock()
        # Unknown until the first operation: anything may have been loaded before this process started.
        self._loaded: Workload | None = None

    async def enter(self, workload: Workload) -> None:
        """Wait for the workload's turn and make sure only its models are loaded. Pair with ``leave``."""
        if await self._lock.acquire(workload):
            logger.info("single machine mode turn taken after waiting", workload=workload)
        try:
            # Requests admitted together all pass through here: the first one unloads, the rest find it done.
            async with self._switching:
                if self._loaded is not workload:
                    await self._unload_others(workload)
                    self._loaded = workload
        except BaseException:
            self.leave()
            raise

    def leave(self) -> None:
        """End one operation. The models stay loaded until another workload needs the memory."""
        self._lock.release()

    async def _unload_others(self, workload: Workload) -> None:
        leaving = [self._loaded] if self._loaded else [other for other in Workload if other is not workload]
        logger.info("single machine mode switching workload", workload=workload, previous=self._loaded)
        # A dict keeps one of each unloader, in order.
        for unload in dict.fromkeys(_UNLOADERS[other] for other in leaving):
            await unload()


_coordinator = _Coordinator()


@asynccontextmanager
async def exclusive(workload: Workload) -> AsyncGenerator[None]:
    """Run the body as one operation of ``workload``."""
    if not get_settings().single_machine_mode:
        yield
        return

    await _coordinator.enter(workload)
    try:
        yield
    finally:
        _coordinator.leave()


async def exclusive_stream[T](
    workload: Workload, open_stream: Callable[[], Awaitable[AsyncGenerator[T]]]
) -> AsyncGenerator[T]:
    """Open a stream as one operation of ``workload``, which lasts until the returned stream ends or is closed."""
    if not get_settings().single_machine_mode:
        return await open_stream()

    await _coordinator.enter(workload)
    try:
        return _ExclusiveStream(await open_stream(), _coordinator.leave)
    except BaseException:
        _coordinator.leave()
        raise


class _ExclusiveStream[T](AsyncGenerator[T]):
    """Relays a stream and calls ``leave`` once when it is exhausted, fails, or is closed.

    A class, because closing a generator function that was never started skips its ``finally``, and a response that
    fails before its first event would then hold the lock forever.
    """

    def __init__(self, events: AsyncGenerator[T], leave: Callable[[], None]) -> None:
        self._events = events
        self._leave: Callable[[], None] | None = leave

    async def asend(self, value: None) -> T:
        """The next event."""
        try:
            return await self._events.asend(value)
        except BaseException:
            self._left()
            raise

    async def athrow(
        self,
        typ: type[BaseException] | BaseException,
        val: BaseException | object = None,
        tb: TracebackType | None = None,
        /,
    ) -> T:
        """Raise inside the stream."""
        try:
            if isinstance(typ, BaseException):
                return await self._events.athrow(typ)
            return await self._events.athrow(typ, val, tb)
        except BaseException:
            self._left()
            raise

    async def aclose(self) -> None:
        """Close the stream."""
        try:
            await self._events.aclose()
        finally:
            self._left()

    def _left(self) -> None:
        if self._leave:
            leave, self._leave = self._leave, None
            leave()
