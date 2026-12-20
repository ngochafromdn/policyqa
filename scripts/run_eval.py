#!/usr/bin/env python
"""Run one or more systems over a benchmark split. Resumable: re-running skips done questions.

    # one system
    python scripts/run_eval.py --system configs/systems/b3_dense_rag.yaml --split dev
    # all baselines + proposed
    python scripts/run_eval.py --system configs/systems/{b1_bm25,b2_closed_book,b3_dense_rag,proposed}.yaml --split dev
    # incremental additions / removal ablations
    python scripts/run_eval.py --ablations configs/ablations.yaml --group removal --split test
"""
import argparse
import logging
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from policyqa.config import ROOT, load_config, resolve  # noqa: E402
from policyqa.evaluation.benchmark import load_benchmark  # noqa: E402
from policyqa.evaluation.runner import run_system  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", nargs="*", default=[])
    ap.add_argument("--ablations", default=None)
    ap.add_argument("--group", default="all", choices=["incremental", "removal", "all"])
    ap.add_argument("--only", nargs="*", default=None, help="run only these ablation names")
    ap.add_argument("--benchmark", default="data/benchmark/benchmark.jsonl")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--set", nargs="*", default=[], help="overrides applied to every system")
    ap.add_argument("--tag", default="", help="suffix for run directory names")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--allow-unfrozen", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    jobs = [(None, s, []) for s in args.system]
    if args.ablations:
        ab = yaml.safe_load((ROOT / args.ablations).read_text())
        for grp in (["incremental", "removal"] if args.group == "all" else [args.group]):
            for v in ab[grp]:
                if args.only is None or v["name"] in args.only:
                    jobs.append((v["name"], v["base"], v.get("set", [])))
    if not jobs:
        ap.error("give --system and/or --ablations")

    items = load_benchmark(ROOT / args.benchmark, args.split)
    print(f"{len(items)} questions in split '{args.split}'")
    for name, base, sets in jobs:
        cfg = load_config(base, list(sets) + args.set)
        if name:
            cfg["system"]["name"] = name
        sysname = cfg["system"]["name"]
        out = resolve(cfg, cfg["paths"]["runs_dir"]) / f"{sysname}_{args.split}{args.tag}"
        path = run_system(cfg, items, out, args.split, args.allow_unfrozen, args.limit)
        print(f"{sysname}: {path}")


if __name__ == "__main__":
    main()
