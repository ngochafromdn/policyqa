#!/usr/bin/env python
"""Ask one question from the command line.

    python scripts/ask.py "Can faculty share their W&M password?"
    python scripts/ask.py --config configs/systems/b3_dense_rag.yaml "..." --set generation.provider=mock
"""
import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from policyqa.config import load_config  # noqa: E402
from policyqa.pipeline import PolicyQA  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--json", action="store_true", help="print the full record")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    cfg = load_config(args.config, args.set)
    resp = PolicyQA(cfg).answer(args.question)
    if args.json:
        print(json.dumps(resp.to_record(), indent=2, ensure_ascii=False))
        return
    print(f"[{resp.system}] decision={resp.decision} flags={resp.flags}\n")
    print(resp.answer, "\n")
    for p in resp.passages:
        print(f"  {p.source_id} {p.score:7.3f}  {p.chunk.chunk_id:45s} {p.chunk.header[:70]}")
    print(f"\ntimings={ {k: round(v, 3) for k, v in resp.timings.items()} } usage={resp.usage}")


if __name__ == "__main__":
    main()
