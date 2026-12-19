#!/usr/bin/env python
"""Inspect what step 1 crawled and parsed.

    python3 scripts/show_corpus.py                                  # one line per document
    python3 scripts/show_corpus.py --doc acceptable-use-faculty-staff   # full parsed text + metadata
    python3 scripts/show_corpus.py --doc smoking --open             # also open the raw saved page
    python3 scripts/show_corpus.py --exclusions                     # what was skipped and why
    python3 scripts/show_corpus.py --search password                # which documents mention a word
"""
import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from policyqa.config import load_config, resolve  # noqa: E402
from policyqa.ingest.build_corpus import load_documents  # noqa: E402
from policyqa.textutils import count_tokens  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc", default=None, help="doc_id to print in full")
    ap.add_argument("--open", action="store_true", help="open the raw snapshot of --doc")
    ap.add_argument("--exclusions", action="store_true")
    ap.add_argument("--search", default=None)
    args = ap.parse_args()
    cfg = load_config()
    corpus = resolve(cfg, cfg["paths"]["corpus_file"])
    docs = load_documents(corpus)
    man = json.loads(resolve(cfg, cfg["paths"]["manifest_file"]).read_text())

    if args.exclusions:
        ex = man["exclusions"]
        print(f"{len(ex)} exclusions")
        for reason, n in Counter(e["reason"] for e in ex).most_common():
            print(f"  {n:3d}  {reason}")
        print()
        for e in ex:
            print(f"- {e['reason']}: {e['url']}" + (f"\n    text: {e['text'][:150]}" if e.get("text") else ""))
        return

    if args.search:
        w = args.search.lower()
        for d in docs:
            hits = [b for b in d.blocks if w in b.text.lower()]
            if hits:
                print(f"{d.doc_id}  ({len(hits)} blocks)")
                for b in hits[:3]:
                    print(f"    [{b.section_key}] {b.text[:160]}")
        return

    if args.doc:
        d = next((x for x in docs if x.doc_id == args.doc), None)
        if d is None:
            sys.exit(f"no doc '{args.doc}'. Run without --doc to list doc_ids.")
        print(f"TITLE      {d.title}\nURL        {d.url}\nTYPE       {d.source_type}   category: {d.category}")
        print(f"OFFICE     {d.office}\nAUDIENCE   {d.audience}  verified={d.audience_verified} ({d.audience_source})")
        print(f"EFFECTIVE  {d.effective_date_raw!r} -> {d.effective_date}")
        print(f"UPDATED    {d.last_updated_raw!r} -> {d.last_updated}")
        print(f"REVIEWED   {d.last_reviewed_raw!r} -> {d.last_reviewed}")
        print(f"NEXT REV.  {d.next_review_raw!r} -> {d.next_review}")
        print(f"SNAPSHOT   data/raw/{d.snapshot_path}  (sha256 {d.sha256[:12]}…, crawled {d.crawl_ts})")
        print(f"TOKENS     {count_tokens(d.full_text)}   blocks: {len(d.blocks)}\n")
        prev = None
        for b in d.blocks:
            if b.section_key != prev:
                print(f"\n## {b.section_key}")
                prev = b.section_key
            page = f"(p.{b.page}) " if b.page else ""
            print(f"  {page}{b.text}")
        if args.open:
            subprocess.run(["open", str(resolve(cfg, cfg["paths"]["raw_dir"]) / d.snapshot_path)])
        return

    print(f"{man['n_documents']} documents, {man['n_tokens']} tokens ({man['tokenizer']}), "
          f"{len(man['exclusions'])} exclusions\n")
    print(f"{'doc_id':48s} {'type':4s} {'tokens':>6s}  category")
    for d in docs:
        print(f"{d.doc_id:48s} {d.source_type:4s} {count_tokens(d.full_text):6d}  {d.category}")


if __name__ == "__main__":
    main()
