#!/usr/bin/env python
"""Keep one record per question in run outputs (prefer a non-error record, else the first seen).

Needed when the same run was launched twice and both processes appended to one outputs.jsonl:
    python scripts/dedupe_outputs.py runs/<run>/outputs.jsonl [...]
"""
import json
import sys
from pathlib import Path

for p in map(Path, sys.argv[1:]):
    recs = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    keep = {}
    for r in recs:
        q = r["qid"]
        if q not in keep or (keep[q].get("decision") == "error" and r.get("decision") != "error"):
            keep[q] = r
    errs = sum(r.get("decision") == "error" for r in keep.values())
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep.values()))
    print(f"{p.parent.name}: {len(recs)} -> {len(keep)} (errors {errs})")
