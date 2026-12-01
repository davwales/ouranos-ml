"""A lock that many requests of one workload share and that different workloads take in turns."""

import asyncio
from collections import deque
from enum import StrEnum


class Workload(StrEnum):
    """A kind of model that needs the GPU to itself."""

    TEXT = "text"
    IMAGE = "image"
    VIDEO = "video"


class WorkloadLock:
    """Lets any number of holders in at once, as long as they all run the same workload.

    A request for another workload waits until every current holder has released. Waiters are served in arrival
    order, and a request never overtakes a waiter, even one for the workload that is running: otherwise a steady
    flow of chat requests would keep an image request waiting forever.
    """

    def __init__(self) -> None:
        self._workload: Workload | None = None
        self._holders = 0
        self._waiters: deque[tuple[Workload, asyncio.Future[None]]] = deque()

    async def acquire(self, workload: Workload) -> bool:
        """Wait for a turn, and return whether there was any waiting. Every acquire needs one ``release``."""
        if not self._waiters and self._admits(workload):
            self._admit(workload)
            return False

        waiter = (workload, asyncio.get_running_loop().create_future())
        self._waiters.append(waiter)
        try:
            await waiter[1]
        except asyncio.CancelledError:
            if waiter in self._waiters:
                self._waiters.remove(waiter)
                # The requests queued behind this one may no longer have anything to wait for.
                self._admit_waiters()
            elif not waiter[1].cancelled():
                # Admitted and cancelled in the same moment: hand the turn back.
                self.release()
            raise
        return True

    def release(self) -> None:
        """Give up one hold. Once the last holder has, the next waiting workload gets its turn."""
        self._holders -= 1
        self._admit_waiters()

    def _admits(self, workload: Workload) -> bool:
        return self._holders == 0 or self._workload is workload

    def _admit(self, workload: Workload) -> None:
        self._workload = workload
        self._holders += 1

    def _admit_waiters(self) -> None:
        """Admit waiters from the front of the queue until one has to wait for the current holders."""
        while self._waiters and self._admits(self._waiters[0][0]):
            workload, admitted = self._waiters.popleft()
            if not admitted.cancelled():
                self._admit(workload)
                admitted.set_result(None)
