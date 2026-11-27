"""Thread-pool helper that stops cleanly on Ctrl-C or on the first error.

On any exception in the caller (KeyboardInterrupt included) or in a task:
queued tasks are cancelled, tasks not yet started skip their work, and the
helper waits for requests already in flight to finish before re-raising. So
when the caller then cleans up, no worker can still be writing to B2.
"""

import threading
from concurrent.futures import ThreadPoolExecutor


class _Stopped(Exception):
    pass


def run_parallel(fn, items, workers: int) -> list:
    """fn(item) for every item on `workers` threads; results in item order."""
    stop = threading.Event()

    def task(item):
        if stop.is_set():
            raise _Stopped
        return fn(item)

    ex = ThreadPoolExecutor(max_workers=workers)
    futures = []
    try:
        futures = [ex.submit(task, item) for item in items]
        results = [f.result() for f in futures]
    except BaseException:
        stop.set()
        for f in futures:
            f.cancel()
        _drain(ex)
        raise
    ex.shutdown(wait=True)
    return results


def _drain(ex: ThreadPoolExecutor) -> None:
    """Wait for in-flight tasks, even if Ctrl-C is pressed again meanwhile."""
    while True:
        try:
            ex.shutdown(wait=True, cancel_futures=True)
            return
        except KeyboardInterrupt:
            continue
