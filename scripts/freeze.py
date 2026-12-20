#!/usr/bin/env python
"""Freeze model IDs, prompts, settings and the corpus hash before held-out testing.

    python scripts/freeze.py configs/systems/*.yaml
    python scripts/freeze.py configs/systems/*.yaml --ablations configs/ablations.yaml \
        --set generation.provider=openai generation.model=Qwen/Qwen3-8B ...
Writes configs/frozen.json. run_eval.py refuses the test split if anything changed. --set must
match the overrides the test runs use (scripts/run_vllm_eval.sh prints them).
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from policyqa.config import ROOT, load_config  # noqa: E402
from policyqa.evaluation.runner import FROZEN, environment, freeze_record  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--ablations", default=None, help="also freeze every ablation variant")
    ap.add_argument("--set", nargs="*", default=[], help="overrides applied to every system")
    args = ap.parse_args()
    out = {"frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "environment": environment(), "systems": {}}
    out["overrides"] = args.set
    for c in args.configs:
        cfg = load_config(c, list(args.set))
        out["systems"][cfg["system"]["name"]] = freeze_record(cfg)
    if args.ablations:
        import yaml
        ab = yaml.safe_load((ROOT / args.ablations).read_text())
        for grp in ("incremental", "removal"):
            for v in ab[grp]:
                cfg = load_config(v["base"], list(v.get("set", [])) + list(args.set))
                cfg["system"]["name"] = v["name"]
                out["systems"][v["name"]] = freeze_record(cfg)
    FROZEN.write_text(json.dumps(out, indent=2))
    print(f"froze {list(out['systems'])} -> {FROZEN}")


if __name__ == "__main__":
    main()
