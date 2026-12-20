#!/usr/bin/env python
"""Grade run outputs for correctness (0/1/2) with an LLM judge on an OpenAI-compatible server.

    python scripts/llm_judge.py --runs runs/*_dev_qwen3-8b runs/B1_bm25_dev \
        --base-url http://127.0.0.1:8200/v1 --model google/gemma-4-31B-it-qat-w4a16-ct
    python scripts/score.py --runs runs/B1_bm25_dev runs/*_dev_qwen3-8b --llm-judge --out reports/dev_qwen3-8b

Writes runs/<run>/llm_judge.jsonl and resumes from it.
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from policyqa.config import ROOT  # noqa: E402
from policyqa.evaluation.benchmark import load_benchmark  # noqa: E402
from policyqa.evaluation.llm_judge import PROMPT_VERSION, judge_run  # noqa: E402
from policyqa.generation.llm import LLM  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--benchmark", default="data/benchmark/benchmark.jsonl")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--thinking", action="store_true", help="leave the judge's thinking mode on")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    items = {i["id"]: i for i in load_benchmark(ROOT / args.benchmark)}
    llm = LLM({"provider": "openai", "model": args.model, "base_url": args.base_url, "temperature": 0.0,
               "max_tokens": 300, "timeout_seconds": 300, "structured_output": True,
               "enable_thinking": True if args.thinking else False, "retry_attempts": 4})
    print(f"judge prompt version {PROMPT_VERSION}")
    for r in args.runs:
        new, total = judge_run(Path(r), items, llm, workers=args.workers)
        print(f"{Path(r).name}: judged {new} new of {total}")


if __name__ == "__main__":
    main()
