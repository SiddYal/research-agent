"""Live job updates for browsers watching a job, passed from worker threads to the event loop.

Held in memory: watchers must be connected to the process that runs the job. More than one
server instance would need Redis or Postgres LISTEN/NOTIFY here; the page also polls, so
it would still work without that, only less promptly.
"""

from __future__ import annotations

import asyncio
import threading
from collections import defaultdict
from contextlib import suppress
from typing import Any

Message = tuple[str, Any]  # ("update", None): fetch the job again | ("draft", text) | ("reset", None)
MAX_WATCHERS = 10  # per job


class Broadcaster:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._watchers: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[Message]]]] = defaultdict(list)
        self._drafts: dict[str, str] = {}  # the text written so far, for someone who connects midway

    def full(self, job_id: str) -> bool:
        with self._lock:
            return len(self._watchers.get(job_id, [])) >= MAX_WATCHERS

    def watch(self, job_id: str) -> asyncio.Queue[Message]:
        """Call from the event loop that will read the queue."""
        queue: asyncio.Queue[Message] = asyncio.Queue()
        with self._lock:
            self._watchers[job_id].append((asyncio.get_running_loop(), queue))
            if draft := self._drafts.get(job_id):
                queue.put_nowait(("draft", draft))
        return queue

    def unwatch(self, job_id: str, queue: asyncio.Queue[Message]) -> None:
        with self._lock:
            left = [w for w in self._watchers.pop(job_id, []) if w[1] is not queue]
            if left:
                self._watchers[job_id] = left

    def _send(self, job_id: str, message: Message) -> None:  # with the lock held, so order is kept
        for loop, queue in self._watchers.get(job_id, []):
            with suppress(RuntimeError):  # that loop has closed
                loop.call_soon_threadsafe(queue.put_nowait, message)

    def updated(self, job_id: str, finished: bool = False) -> None:
        with self._lock:
            if finished:
                self._drafts.pop(job_id, None)
            self._send(job_id, ("update", None))

    def draft(self, job_id: str, text: str | None) -> None:
        """The next piece of the report being written; None when a new draft starts."""
        with self._lock:
            self._drafts[job_id] = "" if text is None else self._drafts.get(job_id, "") + text
            self._send(job_id, ("reset", None) if text is None else ("draft", text))
