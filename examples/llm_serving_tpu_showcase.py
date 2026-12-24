"""CLI wrapper running `libtpu.examples.llm_serving_tpu_showcase`."""

from __future__ import annotations

import sys
from collections.abc import Sequence

from libtpu.examples.llm_serving_tpu_showcase import main as _serving_main


def main(argv: Sequence[str] | None = None) -> int:
    """Invokes `libtpu.examples.llm_serving_tpu_showcase.main`.

    Args:
        argv: Optional CLI argument sequence (defaults to `sys.argv[1:]`).

    Returns:
        Exit code (`0` on success, non-zero on failure).
    """
    return _serving_main(argv)


if __name__ == "__main__":
    sys.exit(main())
