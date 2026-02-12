"""Convenience wrapper: `python run.py ...` maps to `techforecast run ...`."""

import sys

from techforecast.cli import main

if __name__ == "__main__":
    if len(sys.argv) == 1 or sys.argv[1] not in {"prerun", "run", "postrun"}:
        sys.argv.insert(1, "run")
    main()
