"""Module entrypoint enabling `python -m libtpu` CLI execution."""

from __future__ import annotations

import sys

from libtpu._cli_env import main

if __name__ == "__main__":
    sys.exit(main())
