"""Console entry point: shows the command is alive before its first own output line.

Loading PyTorch, lightly and boto3, opening the B2 client and checking the device can
take several seconds on a cold start; until the CLI prints its first progress or log
line, a "starting" line naming the current step appears every 2 seconds.
"""

import importlib
import sys
import threading
import time

from .progress import FIRST_LINE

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
    state = {"step": STARTUP_STEPS[0][0]}

    def tick():
        while not done.wait(2.0) and not FIRST_LINE.is_set():
            print(f"starting: {state['step']} [{time.monotonic() - start:.0f}s]",
                  file=sys.stderr, flush=True)

    threading.Thread(target=tick, daemon=True).start()
    try:
        for step, module in STARTUP_STEPS:
            state["step"] = step
            importlib.import_module(module)
        state["step"] = "reading configuration and connecting to B2"
        from .cli import main as cli_main
        return cli_main()
    finally:
        done.set()


if __name__ == "__main__":
    sys.exit(main())
