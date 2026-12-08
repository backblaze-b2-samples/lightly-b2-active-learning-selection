"""Console entry point: shows the command is alive before its first own output line.

Loading PyTorch, lightly and boto3, opening the B2 client and checking the device can
take several seconds on a cold start. The first "starting" line prints at once, before
any library loads; until the CLI prints its first progress or log line, a "starting"
line naming the current step repeats every 2 seconds.
"""

import importlib
import sys
import threading
import time

from .errors import INTERRUPTED_EXIT_CODE
from .progress import FIRST_LINE, STARTUP, log, startup_step

# (step shown to the user, module imported in that step), in order
STARTUP_STEPS = (
    ("loading PyTorch", "torch"),
    ("loading torchvision", "torchvision"),
    ("loading lightly", "lightly"),
    ("loading boto3", "boto3"),
    ("loading the CLI", "b2_active_learning.cli"),
)


def main() -> int:
    start = time.monotonic()
    done = threading.Event()
    startup_step(STARTUP_STEPS[0][0])
    print(f"starting: {STARTUP['step']}", file=sys.stderr, flush=True)  # at once, before heavy imports

    def tick():
        while not done.wait(2.0) and not FIRST_LINE.is_set():
            print(f"starting: {STARTUP['step']} [{time.monotonic() - start:.0f}s]",
                  file=sys.stderr, flush=True)

    threading.Thread(target=tick, daemon=True).start()
    try:
        for step, module in STARTUP_STEPS:
            startup_step(step)
            importlib.import_module(module)
        startup_step("reading configuration")
        from .cli import main as cli_main
        return cli_main()
    except KeyboardInterrupt:
        # Ctrl-C while the libraries load: nothing has been read or written yet.
        done.set()
        log(f"interrupted while {STARTUP['step']}: nothing was read or written")
        return INTERRUPTED_EXIT_CODE
    finally:
        done.set()


if __name__ == "__main__":
    sys.exit(main())
