"""Locate `pycaltransfer` portably.

The package is vendored under `src/pycaltransfer-0.1.8/`. On a fresh machine it may
not be pip-installed, so the bundled copy is preferred and an installed distribution is
only a fallback. Never hard-code an absolute path.
"""

from __future__ import annotations

import sys
from pathlib import Path

VENDOR_ROOT = Path(__file__).resolve().parent / "pycaltransfer-0.1.8"

_cached = None


def pycaltransfer():
    """Return the `pycaltransfer.caltransfer` module, importing it on first use."""
    global _cached
    if _cached is not None:
        return _cached

    if VENDOR_ROOT.is_dir() and str(VENDOR_ROOT) not in sys.path:
        # Put the bundled copy first so behaviour is identical on every machine.
        sys.path.insert(0, str(VENDOR_ROOT))

    import pycaltransfer.caltransfer as caltransfer  # noqa: E402

    _cached = caltransfer
    return caltransfer
