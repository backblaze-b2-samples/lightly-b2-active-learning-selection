"""Console entry point: shows the command is alive before its first own output line.

Loading PyTorch, lightly and boto3, opening the B2 client and checking the device can
take several seconds on a cold start; until the CLI prints its first progress or log
line, a "starting" line appears every 2 seconds.
"""

import sys
import threading
import time

from .progress import FIRST_LINE


def main() -> int:
    start = time.monotonic()
    done = threading.Event()

    def tick():
        while not done.wait(2.0) and not FIRST_LINE.is_set():
            print(f"starting: loading PyTorch, lightly and boto3, connecting to B2 "
                  f"[{time.monotonic() - start:.0f}s]", file=sys.stderr, flush=True)

    threading.Thread(target=tick, daemon=True).start()
    try:
        from .cli import main as cli_main
        return cli_main()
    finally:
        done.set()


if __name__ == "__main__":
    sys.exit(main())
