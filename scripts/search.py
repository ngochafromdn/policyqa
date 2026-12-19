#!/usr/bin/env python
"""Retrieval only (no LLM): show the top passages a system would hand to the generator.

    python3 scripts/search.py "Can faculty share their password?"
    python3 scripts/search.py "Can faculty share their password?" --config configs/systems/b3_dense_rag.yaml
    python3 scripts/search.py "..." --set retrieval.mode=bm25 retrieval.reranker.enabled=false
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from policyqa.config import load_config  # noqa: E402
from policyqa.retrieval.index import CorpusIndex  # noqa: E402
from policyqa.retrieval.retriever import Retriever  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--config", default="configs/systems/proposed.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--show-text", action="store_true", help="print each passage's text")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    cfg = load_config(args.config, args.set)
    idx = CorpusIndex(cfg)
    rr = Retriever(idx, cfg).retrieve(args.question)
    app = rr.applicability
    r = cfg["retrieval"]
    print(f"mode={r['mode']} rerank={r['reranker']['enabled']} filters={r['filters']['enabled']} "
          f"chunks={cfg['chunking']['strategy']}")
    print(f"question audience={sorted(app.audience) or '-'} year={app.year or '-'} flags={app.flags}")
    if app.filtered_out:
        print(f"filtered out (audience): {app.filtered_out}")
    if app.clarify:
        print(f"CLARIFY -> {app.clarify}")
    for n in app.notes:
        print(f"NOTE -> {n}")
    print()
    for p in rr.passages:
        d = idx.docs[p.chunk.doc_id]
        sc = " ".join(f"{k}={v:.3f}" for k, v in p.scores.items())
        print(f"{p.source_id}  {p.chunk.chunk_id}  [{sc}]")
        print(f"    {p.chunk.header}  ({p.chunk.n_tokens} tok)  {d.url}")
        if args.show_text:
            print("    " + p.chunk.text.replace("\n", "\n    ")[:1500])
        print()
    print({k: round(v, 3) for k, v in rr.timings.items()})


if __name__ == "__main__":
    main()
