#!/usr/bin/env python
"""Blind grading workflow.

    # 1) export anonymised sheets (each grader gets the >=50 shared questions + half the rest)
    python scripts/grading.py export --runs runs/*_test --graders HH FL HN --shared 50 --out grading/test
    # 2) graders fill correctness_0_1_2 (+ support/citation/failure columns) in their CSV
    # 3) agreement on the shared questions
    python scripts/grading.py agreement --sheets grading/test/grading_HH.csv grading/test/grading_FL.csv \
        --key grading/test/KEY_do_not_open_until_grading_done.json
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from policyqa.config import ROOT  # noqa: E402
from policyqa.evaluation.benchmark import load_benchmark  # noqa: E402
from policyqa.evaluation.grading import export_sheets, load_grades  # noqa: E402
from policyqa.evaluation.report import load_run  # noqa: E402
from policyqa.evaluation.stats import agreement  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--runs", nargs="+", required=True)
    e.add_argument("--benchmark", default="data/benchmark/benchmark.jsonl")
    e.add_argument("--graders", nargs="+", required=True)
    e.add_argument("--shared", type=int, default=50)
    e.add_argument("--out", required=True)
    a = sub.add_parser("agreement")
    a.add_argument("--sheets", nargs="+", required=True)
    a.add_argument("--key", required=True)
    args = ap.parse_args()

    if args.cmd == "export":
        items = {i["id"]: i for i in load_benchmark(ROOT / args.benchmark)}
        runs = dict(load_run(Path(r)) for r in args.runs)
        info = export_sheets(runs, items, ROOT / args.out, args.graders, args.shared)
        print(json.dumps(info, indent=2))
    else:
        grades = load_grades([Path(s) for s in args.sheets], Path(args.key))
        by = defaultdict(dict)
        for g in grades:
            if g["correctness"] is not None:
                by[(g["system"], g["qid"])][g["grader"]] = g["correctness"]
        graders = sorted({g["grader"] for g in grades})
        for i in range(len(graders)):
            for j in range(i + 1, len(graders)):
                a_, b_ = graders[i], graders[j]
                pairs = [(v[a_], v[b_]) for v in by.values() if a_ in v and b_ in v]
                if pairs:
                    res = agreement([p[0] for p in pairs], [p[1] for p in pairs])
                    print(f"{a_} vs {b_}: {json.dumps(res)}")


if __name__ == "__main__":
    main()
