"""Load the frozen CPU ACT distribution supplied by the lab workspace."""

from __future__ import annotations

import sys
from pathlib import Path


def load_actor(deploy: Path, variant: str):
    """Build a fresh policy without leaving deployment imports on the Python path."""
    import cv2
    import torch

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    original = sys.path[:]
    try:
        # The frozen deployment bundle imports siblings by name during construction.
        sys.path.insert(0, str(deploy))
        import cpu_app

        if Path(cpu_app.__file__).resolve() != (deploy / "cpu_app.py").resolve():
            raise ImportError("A different ACT bundle is already loaded")
        actor = cpu_app.build(variant, root=deploy, verify=False)
    finally:
        sys.path[:] = original
    actor.reset()
    return actor
