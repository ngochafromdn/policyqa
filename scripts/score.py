#!/usr/bin/env python
"""Score runs: retrieval, decisions, post-hoc claim/citation support, efficiency, human grades,
paired differences vs B3, and a markdown report.

    python scripts/score.py --runs runs/*_dev --out reports/dev
    python scripts/score.py --runs runs/*_test --grades grading/test/grading_*.csv \
        --key grading/test/KEY_do_not_open_until_grading_done.json --out reports/test
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from policyqa.config import ROOT, load_config, resolve  # noqa: E402
from policyqa.evaluation.benchmark import load_benchmark  # noqa: E402
from policyqa.evaluation.grading import load_grades  # noqa: E402
from policyqa.evaluation.llm_judge import load_llm_grades  # noqa: E402
from policyqa.evaluation.metrics import PostHocJudge  # noqa: E402
from policyqa.evaluation.report import build_report, load_run, per_question_table  # noqa: E402
from policyqa.ingest.build_corpus import load_documents  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--benchmark", default="data/benchmark/benchmark.jsonl")
    ap.add_argument("--baseline", default="B3_dense_rag")
    ap.add_argument("--grades", nargs="*", default=[])
    ap.add_argument("--key", default=None)
    ap.add_argument("--llm-judge", action="store_true",
                    help="use runs/<run>/llm_judge.jsonl (scripts/llm_judge.py) as correctness grades")
    ap.add_argument("--no-judge", action="store_true", help="skip post-hoc NLI claim scoring")
    ap.add_argument("--out", default="reports/latest")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    cfg = load_config()
    items = {i["id"]: i for i in load_benchmark(ROOT / args.benchmark)}
    docs = {d.doc_id: d for d in load_documents(resolve(cfg, cfg["paths"]["corpus_file"]))}
    runs = dict(load_run(Path(r)) for r in args.runs)
    if args.grades and args.llm_judge:
        ap.error("use either human --grades or --llm-judge, not both")
    grades = load_grades([Path(g) for g in args.grades], Path(args.key)) if args.grades else None
    if args.llm_judge:
        grades = [g for r in args.runs for g in load_llm_grades(Path(r), load_run(Path(r))[0])]
    judge = None if args.no_judge else PostHocJudge(cfg["support"]["nli_model"], cfg["support"]["entail_threshold"])
    df = per_question_table(runs, items, docs, judge, cfg["retrieval"]["embedder"]["model"], grades)
    build_report(runs, items, df, args.baseline, ROOT / args.out)
    print((ROOT / args.out / "report.md").read_text())


if __name__ == "__main__":
    main()
