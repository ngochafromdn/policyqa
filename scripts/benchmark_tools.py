#!/usr/bin/env python
"""Benchmark utilities.

    python scripts/benchmark_tools.py validate data/benchmark/benchmark.jsonl
    python scripts/benchmark_tools.py split    data/benchmark/benchmark.jsonl      # grouped 1:2 dev/test
    python scripts/benchmark_tools.py sections --doc acceptable-use-faculty-staff  # list valid gold section ids
    python scripts/benchmark_tools.py draft --doc smoking --n 5 --out data/benchmark/drafts.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from policyqa.config import ROOT, load_config, resolve  # noqa: E402
from policyqa.evaluation.benchmark import grouped_split, load_benchmark, save_benchmark, summary, validate  # noqa: E402
from policyqa.generation.llm import LLM, parse_json  # noqa: E402
from policyqa.ingest.build_corpus import load_documents  # noqa: E402

DRAFT_SYSTEM = """You draft evaluation questions for a university-policy QA benchmark. Given one policy,
write questions a student or employee might realistically ask, in their own words (do not copy the
policy's phrasing). For each, give the category (direct | multi_exception | audience_date |
unanswerable | ambiguous), gold_decision (answer | clarify | abstain), a reference answer grounded
ONLY in the policy text, the exact section key(s) it relies on, and a short verbatim evidence span.
Return JSON: {"items": [{"question":..., "category":..., "gold_decision":..., "reference_answer":...,
"section_keys": [...], "evidence": "..."}]}"""


def all_sections(docs):
    return {f"{d.doc_id}::{b.section_key}" for d in docs for b in d.blocks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["validate", "split", "sections", "draft"])
    ap.add_argument("path", nargs="?", default="data/benchmark/benchmark.jsonl")
    ap.add_argument("--doc", default=None)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--out", default="data/benchmark/drafts.jsonl")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--force", action="store_true", help="split: re-split even if splits exist")
    args = ap.parse_args()
    cfg = load_config()
    docs = load_documents(resolve(cfg, cfg["paths"]["corpus_file"]))
    dmap = {d.doc_id: d for d in docs}

    if args.cmd == "sections":
        for d in docs:
            if args.doc in (None, d.doc_id):
                for k in dict.fromkeys(b.section_key for b in d.blocks):
                    print(f"{d.doc_id}::{k}")
        return
    if args.cmd == "validate":
        items = load_benchmark(ROOT / args.path)
        errs = validate(items, dmap, all_sections(docs))
        print("\n".join(errs) if errs else "OK")
        print(json.dumps(summary(items), indent=1))
        return
    if args.cmd == "split":
        items = load_benchmark(ROOT / args.path)
        if items and all(i.get("split") in ("dev", "test") for i in items) and not args.force:
            sys.exit("Every item already has a split (e.g. from review_benchmark.py build, which uses "
                     "data/benchmark/review/plan.json). The split is made once; pass --force to redo it.")
        items = grouped_split(items, seed=args.seed)
        save_benchmark(ROOT / args.path, items)
        print(json.dumps(summary(items), indent=1))
        return
    if args.cmd == "draft":
        # Model-drafted items are NOT benchmark items until a human verifies and edits them.
        llm = LLM(cfg["generation"])
        targets = [dmap[args.doc]] if args.doc else docs
        rows = []
        for d in targets:
            body = "\n".join(f"[{b.section_key}] {b.text}" for b in d.blocks)
            r = llm.complete(DRAFT_SYSTEM, f"POLICY: {d.title}\n{body[:24000]}\n\nWrite {args.n} items.", max_tokens=2500)
            for k, it in enumerate((parse_json(r.text) or {}).get("items", [])):
                rows.append({"id": f"draft-{d.doc_id}-{k}", "question": it.get("question", ""),
                             "category": it.get("category", ""), "family_group": d.family or d.doc_id,
                             "gold_decision": it.get("gold_decision", ""),
                             "reference_answer": it.get("reference_answer", ""),
                             "gold_sections": [f"{d.doc_id}::{s}" for s in it.get("section_keys", [])],
                             "evidence_spans": [{"doc_id": d.doc_id, "text": it.get("evidence", "")}],
                             "applicability": {"audience": None, "date": None},
                             "drafted_by": f"model:{r.model}", "verified_by": [], "notes": "UNVERIFIED"})
        out = ROOT / args.out
        save_benchmark(out, rows)
        print(f"wrote {len(rows)} UNVERIFIED drafts -> {out}")


if __name__ == "__main__":
    main()
