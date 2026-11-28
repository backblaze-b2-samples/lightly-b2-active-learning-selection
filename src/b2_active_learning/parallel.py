"""Thread-pool helper that stops cleanly on Ctrl-C or on the first error.

On any exception in the caller (KeyboardInterrupt included) or in a task:
queued tasks are cancelled, tasks not yet started skip their work, and the
helper waits for requests already in flight to finish before re-raising. So
when the caller then cleans up, no worker can still be writing to B2. On Ctrl-C
it says how many requests are still in flight and updates that count as they finish.
"""

import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait

from .progress import log

# How often the in-flight note repeats while nothing finishes.
NOTE_INTERVAL = 2.0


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
    except BaseException as e:
        stop.set()
        for f in futures:
            f.cancel()
        _drain(ex, futures, announce=isinstance(e, KeyboardInterrupt))
        raise
    ex.shutdown(wait=True)
    return results


def _drain(ex: ThreadPoolExecutor, futures: list, announce: bool = False) -> None:
    """Wait for in-flight tasks, even if Ctrl-C is pressed again meanwhile.

    announce: print how many requests are still in flight, again whenever that number
    changes and at least every NOTE_INTERVAL seconds, until they have all finished."""
    start = time.monotonic()
    last_n, last_at = None, 0.0
    while True:
        try:
            pending = [f for f in futures if not f.done()]
            if announce:
                now = time.monotonic()
                if pending and (len(pending) != last_n or now - last_at >= NOTE_INTERVAL):
                    log(f"interrupted: waiting for {len(pending)} request(s) in flight to finish; "
                        f"nothing new starts [{now - start:.0f}s]")
                    last_n, last_at = len(pending), now
            if pending:
                wait(pending, timeout=0.25)
                continue
            ex.shutdown(wait=True, cancel_futures=True)
            if announce and last_n:
                log(f"interrupted: all requests in flight finished [{time.monotonic() - start:.0f}s]")
            return
        except KeyboardInterrupt:
            continue
