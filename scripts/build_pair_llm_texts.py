#!/usr/bin/env python3
"""Write the pair_id sidecar of Step B llm texts. Does not rewrite frozen pairs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qgen.data.pair_llm import build_pair_llm_texts


def main() -> int:
    print(json.dumps(build_pair_llm_texts(ROOT), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
