#!/usr/bin/env python3
"""Write configs/treatment_v1.freeze.json. Does not run git commands.

Serves: RO3 | Phase 2.8.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qgen.pipeline.treatment_freeze import write_treatment_freeze


def main() -> int:
    parser = argparse.ArgumentParser(description="Hash the Phase 2.8 treatment spec.")
    parser.add_argument("--live-pilot-run", default=None)
    args = parser.parse_args()
    path = write_treatment_freeze(ROOT, live_pilot_run=args.live_pilot_run)
    payload = json.loads(path.read_text(encoding="utf-8"))
    print(json.dumps({"path": str(path), "status": payload["status"], "blockers": payload["blockers"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
