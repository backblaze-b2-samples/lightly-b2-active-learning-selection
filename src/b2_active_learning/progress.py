"""Plain progress lines on stderr, at least every `interval` seconds, so nothing looks hung.

A background heartbeat repeats the latest line (with a fresh elapsed time) whenever
no update printed for `interval` seconds, for example inside one slow training batch
on CPU or a large single-object transfer. Use it as a context manager so the
heartbeat stops when the stage ends, also on errors and Ctrl-C.
"""

import contextvars
import functools
import sys
import threading
import time

DEFAULT_INTERVAL = 2.0


# Set by the first progress or log line; the console entry point prints "starting" lines
# until then (entry.py).
FIRST_LINE = threading.Event()
# What the command is doing before its first line; entry.py shows it on its "starting" lines.
STARTUP = {"step": ""}


def startup_step(text: str) -> None:
    STARTUP["step"] = text


def log(msg: str) -> None:
    FIRST_LINE.set()
    print(msg, file=sys.stderr, flush=True)


class Progress:
    def __init__(self, label: str, total: int | None, unit: str = "", interval: float | None = None,
                 scale: float = 1.0, about: str = ""):
        self.label = label
        self.total = total
        self.unit = unit
        self.scale = scale  # display count/scale, e.g. bytes shown as MB
        self.interval = DEFAULT_INTERVAL if interval is None else interval
        self.count = 0
        self.extra = ""
        self.start = time.monotonic()
        self._last = self.start
        self._lock = threading.Lock()
        self._stop = threading.Event()
        shown = self._fmt(total) if total is not None else None
        start = f"{label}: starting ({shown} {unit})".rstrip() if shown is not None else f"{label}: starting"
        log(f"{start}: {about}" if about else start)  # announce what the step does before it runs
        self._ticker = threading.Thread(target=self._heartbeat, daemon=True)
        self._ticker.start()

    def _fmt(self, n) -> str:
        return f"{n / self.scale:.1f}" if self.scale != 1.0 else str(n)

    def _line(self, extra: str) -> str:
        elapsed = time.monotonic() - self.start
        if self.total:
            pct = 100 * self.count // self.total  # floor: 100% only once the count reaches the total
            body = f"{self._fmt(self.count)}/{self._fmt(self.total)} {self.unit} ({pct}%)"
        elif self.count or self.unit:
            body = f"{self._fmt(self.count)} {self.unit}"
        else:
            body = ""
        text = " ".join(t for t in (body.strip(), extra) if t)
        return f"{self.label}: {text + ' ' if text else ''}[{elapsed:.0f}s]"

    def _emit_if_due(self, force: bool = False) -> None:
        now = time.monotonic()
        if force or now - self._last >= self.interval:
            self._last = now
            log(self._line(self.extra))

    def _heartbeat(self) -> None:
        tick = min(0.25, self.interval / 4)
        while not self._stop.wait(tick):
            with self._lock:
                self._emit_if_due()

    def update(self, n: int = 1, extra: str = "") -> None:
        with self._lock:
            self.count += n
            if extra:
                self.extra = extra
            self._emit_if_due()

    def set(self, count: int, extra: str = "") -> None:
        """Set the absolute count (used for byte transfers)."""
        with self._lock:
            self.count = count
            if extra:
                self.extra = extra
            self._emit_if_due()

    def note(self, extra: str) -> None:
        """Update the detail text without advancing (used for per-batch training lines)."""
        with self._lock:
            self.extra = extra
            self._emit_if_due()

    def close(self) -> None:
        """Stop the heartbeat without a final line."""
        self._stop.set()
        if self._ticker is not threading.current_thread():
            self._ticker.join(timeout=1)

    def done(self, extra: str = "") -> None:
        self.close()
        with self._lock:
            log(self._line(("done " + extra).strip()))

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            if not self._stop.is_set():
                self.done()
        else:
            self.close()
        return False


_STAGE: contextvars.ContextVar = contextvars.ContextVar("stage", default=None)


def stage_note(text: str) -> None:
    """Name the part of the current staged step that is running (shown on its progress lines)."""
    p = _STAGE.get()
    if p is not None:
        p.note(text)


def staged(label: str, about: str = ""):
    """Decorator: run a step that has no natural count inside a heartbeat-only Progress;
    its first line announces `about` (what the step does), and the step names its parts
    with stage_note()."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with Progress(label, None, about=about) as p:
                token = _STAGE.set(p)
                try:
                    result = fn(*args, **kwargs)
                finally:
                    _STAGE.reset(token)
                p.done()
            return result
        return wrapper
    return deco
