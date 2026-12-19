#!/usr/bin/env python
"""Freeze model IDs, prompts, settings and the corpus hash before held-out testing.

    python scripts/freeze.py configs/systems/*.yaml
Writes configs/frozen.json. run_eval.py refuses the test split if anything changed.
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from policyqa.config import load_config  # noqa: E402
from policyqa.evaluation.runner import FROZEN, environment, freeze_record  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    args = ap.parse_args()
    out = {"frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "environment": environment(), "systems": {}}
    for c in args.configs:
        cfg = load_config(c)
        out["systems"][cfg["system"]["name"]] = freeze_record(cfg)
    FROZEN.write_text(json.dumps(out, indent=2))
    print(f"froze {list(out['systems'])} -> {FROZEN}")


if __name__ == "__main__":
    main()
