"""Console entry point: reports progress while PyTorch, lightly and boto3 load.

Importing those libraries can take several seconds on a cold start, before the CLI
can print anything; a line every 2 seconds shows the command is not hung.
"""

import sys
import threading
import time


def main() -> int:
    stop = threading.Event()
    start = time.monotonic()

    def tick():
        while not stop.wait(2.0):
            print(f"starting: loading PyTorch, lightly and boto3 [{time.monotonic() - start:.0f}s]",
                  file=sys.stderr, flush=True)

    threading.Thread(target=tick, daemon=True).start()
    try:
        from .cli import main as cli_main
    finally:
        stop.set()
    return cli_main()


if __name__ == "__main__":
    sys.exit(main())
