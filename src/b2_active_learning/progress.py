"""Plain progress lines on stderr, at most every `interval` seconds, so nothing looks hung."""

import sys
import threading
import time


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


class Progress:
    def __init__(self, label: str, total: int | None, unit: str = "", interval: float = 2.0):
        self.label = label
        self.total = total
        self.unit = unit
        self.interval = interval
        self.count = 0
        self.start = time.monotonic()
        self._last = 0.0
        self._lock = threading.Lock()
        log(f"{label}: starting ({total} {unit})".rstrip() if total is not None else f"{label}: starting")

    def _line(self, extra: str) -> str:
        elapsed = time.monotonic() - self.start
        if self.total:
            pct = 100.0 * self.count / self.total
            body = f"{self.count}/{self.total} {self.unit} ({pct:.0f}%)"
        else:
            body = f"{self.count} {self.unit}"
        return f"{self.label}: {body.strip()}{(' ' + extra) if extra else ''} [{elapsed:.0f}s]"

    def update(self, n: int = 1, extra: str = "") -> None:
        with self._lock:
            self.count += n
            now = time.monotonic()
            if now - self._last >= self.interval:
                self._last = now
                log(self._line(extra))

    def note(self, extra: str) -> None:
        """Report without advancing (used for per-batch training lines)."""
        with self._lock:
            now = time.monotonic()
            if now - self._last >= self.interval:
                self._last = now
                log(self._line(extra))

    def done(self, extra: str = "") -> None:
        log(self._line(("done " + extra).strip()))
