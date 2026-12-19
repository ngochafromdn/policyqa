#!/usr/bin/env python
"""Parse frozen snapshots into data/corpus/documents.jsonl + manifest.json (offline)."""
import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from policyqa.config import load_config, resolve  # noqa: E402
from policyqa.ingest.build_corpus import build_corpus  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--overrides", default="configs/metadata_overrides.yaml")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config)
    corpus = resolve(cfg, cfg["paths"]["corpus_file"])
    docs = build_corpus(cfg, resolve(cfg, cfg["paths"]["raw_dir"]), corpus.parent / "crawl_log.jsonl",
                        corpus, resolve(cfg, cfg["paths"]["manifest_file"]), resolve(cfg, args.overrides))
    man = json.loads(resolve(cfg, cfg["paths"]["manifest_file"]).read_text())
    print(f"documents: {man['n_documents']}  tokens: {man['n_tokens']} ({man['tokenizer']})  "
          f"exclusions: {len(man['exclusions'])}  boilerplate blocks removed: {len(man['boilerplate_removed'])}")
    for d in docs:
        print(f"  {d.doc_id:45s} {d.source_type:4s} blocks={len(d.blocks):3d} aud={d.audience}"
              f"{'(v)' if d.audience_verified else ''} eff={d.effective_date_raw!r} upd={d.last_updated_raw!r}"
              f" rev={d.last_reviewed_raw!r}")


if __name__ == "__main__":
    main()
