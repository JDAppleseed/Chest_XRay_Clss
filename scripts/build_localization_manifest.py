#!/usr/bin/env python3
"""Build the checksummed NIH eight-label bounding-box manifest."""

# ruff: noqa: E402

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from cxr_poc.data.localization_manifest import main

if __name__ == "__main__":
    raise SystemExit(main())
