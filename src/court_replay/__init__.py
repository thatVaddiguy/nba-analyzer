"""Interactive basketball replays from tracking data or broadcast footage."""

import os
import sys

__version__ = "0.1.0"


def _apple_defaults(platform: str = sys.platform, env=os.environ) -> None:
    """On macOS, let PyTorch run ops Metal (MPS) lacks on the CPU instead of failing.

    Must be set before torch is imported, so it lives in the package's init.
    """
    if platform == "darwin":
        env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


_apple_defaults()
