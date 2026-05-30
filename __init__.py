"""scg-NAVA — ComfyUI wrapper nodes for the NAVA joint audio-video model.

Upstream: https://github.com/ernie-research/NAVA
"""

import os
import sys

# Make the vendored ``nava_src`` package importable as a top-level module,
# since upstream uses absolute imports (``from nava_src... import ...``).
_PKG_ROOT = os.path.dirname(os.path.abspath(__file__))
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
