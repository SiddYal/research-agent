"""Run independent calls at the same time, with results in input order."""

from __future__ import annotations

import contextvars
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait


def pmap[T, R](fn: Callable[[T], R], items: Iterable[T], workers: int) -> list[R]:
    """[fn(x) for x in items], up to `workers` at once.

    Each call runs in a copy of the caller's context, because the active UsageMeter is a
    context variable: without it, calls made in threads would escape the job's cost and budget.
    After a failure nothing new starts, and the earliest failure in input order is raised.
    """
    todo = list(items)
    if workers <= 1 or len(todo) <= 1:
        return [fn(x) for x in todo]
    with ThreadPoolExecutor(min(workers, len(todo)), thread_name_prefix="pmap") as pool:
        futures = [pool.submit(contextvars.copy_context().run, fn, x) for x in todo]
        wait(futures, return_when=FIRST_EXCEPTION)
        for f in futures:
            f.cancel()  # no effect unless something failed and this one hasn't started
    for f in futures:
        if not f.cancelled() and (error := f.exception()):
            raise error
    return [f.result() for f in futures]
