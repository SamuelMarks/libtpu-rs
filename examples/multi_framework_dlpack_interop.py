"""CLI wrapper running `libtpu.examples.multi_framework_dlpack_interop`."""

from __future__ import annotations

import sys
from collections.abc import Sequence

from libtpu.examples.multi_framework_dlpack_interop import main as _interop_main


def main(argv: Sequence[str] | None = None) -> int:
    """Invokes `libtpu.examples.multi_framework_dlpack_interop.main`.

    Args:
        argv: Optional CLI argument sequence (defaults to `sys.argv[1:]`).

    Returns:
        Exit code (`0` on success, non-zero on failure).
    """
    return _interop_main(argv)


if __name__ == "__main__":
    sys.exit(main())
