"""Blind human grading sheets, grade import, and automatic failure-type suggestions."""
from __future__ import annotations

import csv
import json
import random
import secrets
from pathlib import Path

GRADE_COLS = ["correctness_0_1_2", "claims_supported_yes_partial_no", "citations_ok_yes_partial_no",
              "failure_type", "notes"]
FAILURE_TYPES = ["none", "retrieval", "exception", "applicability", "unsupported_claim", "decision"]


def _fmt_sources(rec: dict, max_chars: int = 600) -> str:
    cited = {s for c in rec.get("claims", []) for s in (c.get("valid_citations") or [])}
    out = []
    for r in rec.get("retrieved", []):
        if r["source_id"] in cited or rec["decision"] == "retrieval_only":
            t = r.get("text", "")
            out.append(f"[{r['source_id']}] {r.get('header', '')}\n{t[:max_chars]}{'...' if len(t) > max_chars else ''}")
    return "\n\n".join(out)


def export_sheets(runs: dict[str, list[dict]], items: dict[str, dict], out_dir: Path,
                  graders: list[str], n_shared: int = 50, seed: int = 13) -> dict:
    """Write one CSV per grader + a private key file mapping blind ids to systems.

    Every grader grades the same `n_shared` questions (all systems) for agreement; the
    remaining questions are divided between graders. Rows are shuffled and system names
    are hidden behind random ids. Mistaken abstentions are pre-scored 0 per the protocol.
    """
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    qids = sorted(set.intersection(*[{r["qid"] for r in recs} for recs in runs.values()]))
    rng.shuffle(qids)
    shared = set(qids[:n_shared])
    rest = qids[n_shared:]
    own = {g: set(rest[i::len(graders)]) for i, g in enumerate(graders)}
    key = {}
    rows_by_grader: dict[str, list[dict]] = {g: [] for g in graders}
    by_sys = {s: {r["qid"]: r for r in recs} for s, recs in runs.items()}
    for q in qids:
        it = items[q]
        for s, recmap in by_sys.items():
            rec = recmap[q]
            bid = secrets.token_hex(4)
            key[bid] = {"system": s, "qid": q}
            auto = ""
            if it["gold_decision"] == "answer" and rec["decision"] in ("abstain", "clarify"):
                auto = "0"
            row = {"blind_id": bid, "qid": q, "category": it["category"], "question": it["question"],
                   "gold_decision": it["gold_decision"], "reference_answer": it.get("reference_answer", ""),
                   "gold_sections": "; ".join(it.get("gold_sections", [])),
                   "output_decision": rec["decision"], "output_answer": rec["answer"],
                   "cited_sources": _fmt_sources(rec),
                   "correctness_0_1_2": auto, "claims_supported_yes_partial_no": "",
                   "citations_ok_yes_partial_no": "", "failure_type": "",
                   "notes": "auto: mistaken abstention scored 0" if auto else ""}
            for g in graders:
                if q in shared or q in own[g]:
                    rows_by_grader[g].append(dict(row))
    for g, rows in rows_by_grader.items():
        rng.shuffle(rows)
        path = out_dir / f"grading_{g}.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["blind_id"])
            w.writeheader()
            w.writerows(rows)
    (out_dir / "KEY_do_not_open_until_grading_done.json").write_text(json.dumps(key, indent=1))
    (out_dir / "shared_qids.json").write_text(json.dumps(sorted(shared)))
    return {"n_questions": len(qids), "n_shared": len(shared), "rows": {g: len(r) for g, r in rows_by_grader.items()}}


def load_grades(sheet_paths: list[Path], key_path: Path) -> list[dict]:
    key = json.loads(Path(key_path).read_text())
    out = []
    for p in sheet_paths:
        grader = Path(p).stem.replace("grading_", "")
        with open(p, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                k = key.get(row["blind_id"])
                if not k:
                    continue
                c = row.get("correctness_0_1_2", "").strip()
                out.append({"grader": grader, "system": k["system"], "qid": k["qid"],
                            "correctness": int(c) if c in ("0", "1", "2") else None,
                            "claims_supported": row.get("claims_supported_yes_partial_no", "").strip().lower(),
                            "citations_ok": row.get("citations_ok_yes_partial_no", "").strip().lower(),
                            "failure_type": row.get("failure_type", "").strip().lower(),
                            "notes": row.get("notes", "")})
    return out


def suggest_failures(rec: dict, item: dict, ret: dict | None, sup: dict | None, docs: dict) -> list[str]:
    """Automatic first-pass failure labels; humans confirm/override in the grading sheet."""
    labels = []
    g, d = item["gold_decision"], rec["decision"]
    if d != "retrieval_only" and ((g == "answer") != (d in ("answer", "limited")) or (g != "answer" and d != g)):
        labels.append("decision")
    if ret is not None and ret.get("hit@k", 1.0) == 0.0:
        labels.append("retrieval")
    if sup is not None and sup.get("unsupported_claims", 0) > 0:
        labels.append("unsupported_claim")
    aud = (item.get("applicability") or {}).get("audience")
    if aud:
        cited = {r["doc_id"] for r in rec.get("retrieved", [])
                 if r["source_id"] in {s for c in rec.get("claims", []) for s in (c.get("valid_citations") or [])}}
        for did in cited:
            doc = docs.get(did)
            if doc and doc.audience_verified and doc.audience and aud not in doc.audience and "all" not in doc.audience:
                labels.append("applicability")
                break
    return labels
