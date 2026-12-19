#!/usr/bin/env python
"""Chunk the corpus and pre-compute embeddings for one or more system configs; print counts.

    python scripts/build_index.py configs/systems/proposed.yaml configs/systems/b3_dense_rag.yaml
"""
import argparse
import logging
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from policyqa.config import load_config  # noqa: E402
from policyqa.retrieval.index import CorpusIndex, chunk_signature  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="*", default=["configs/systems/proposed.yaml"])
    ap.add_argument("--no-embed", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for c in args.configs:
        cfg = load_config(c)
        idx = CorpusIndex(cfg)
        n = [ch.n_tokens for ch in idx.chunks]
        print(f"{c}: {chunk_signature(cfg)}  docs={len(idx.docs)} chunks={len(idx.chunks)} "
              f"tokens/chunk median={statistics.median(n):.0f} min={min(n)} max={max(n)}  -> {idx.dir}")
        if not args.no_embed and cfg["retrieval"]["mode"] in ("dense", "hybrid"):
            idx.embeddings()


if __name__ == "__main__":
    main()
