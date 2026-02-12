"""Convenience wrapper: `python postrun.py ...` maps to `techforecast postrun ...`."""

import sys

from techforecast.cli import main

if __name__ == "__main__":
    if len(sys.argv) == 1 or sys.argv[1] not in {"prerun", "run", "postrun"}:
        sys.argv.insert(1, "postrun")
    main()
