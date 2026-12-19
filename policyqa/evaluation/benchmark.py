"""Benchmark schema, validation, and the grouped 1:2 dev/test split.

One JSON object per line:
{
  "id": "q0001",
  "question": "Can faculty share their W&M password with a colleague?",
  "category": "direct",                 # direct | multi_exception | audience_date | unanswerable | ambiguous
  "family_group": "aup-passwords",      # paraphrases / same policy family share a group (leakage control)
  "split": "dev",                       # dev | test (assigned by split_benchmark)
  "gold_decision": "answer",            # answer | clarify | abstain
  "reference_answer": "No. Item 6 ...",
  "gold_sections": ["acceptable-use-faculty-staff::(intro)"],   # doc_id::section key
  "evidence_spans": [{"doc_id": "acceptable-use-faculty-staff", "text": "shall not be shared with others"}],
  "applicability": {"audience": "faculty_staff", "date": null},
  "drafted_by": "human",                # human | model
  "verified_by": ["HH"],                # every item needs >= 1 human verifier
  "notes": ""
}
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict

from ..textutils import read_jsonl, write_jsonl

CATEGORIES = ("direct", "multi_exception", "audience_date", "unanswerable", "ambiguous")
DECISIONS = ("answer", "clarify", "abstain")
TARGETS = {"direct": 120, "multi_exception": 60, "audience_date": 45, "unanswerable": 45, "ambiguous": 30}


def validate(items: list[dict], docs: dict | None = None, sections: set[str] | None = None) -> list[str]:
    errs = []
    seen = set()
    for it in items:
        q = it.get("id", "?")
        if q in seen:
            errs.append(f"{q}: duplicate id")
        seen.add(q)
        for k in ("question", "category", "gold_decision", "family_group"):
            if not it.get(k):
                errs.append(f"{q}: missing {k}")
        if it.get("category") not in CATEGORIES:
            errs.append(f"{q}: bad category {it.get('category')}")
        if it.get("gold_decision") not in DECISIONS:
            errs.append(f"{q}: bad gold_decision {it.get('gold_decision')}")
        if it.get("gold_decision") == "answer" and not it.get("gold_sections"):
            errs.append(f"{q}: answerable item without gold_sections")
        if it.get("category") == "unanswerable" and it.get("gold_decision") != "abstain":
            errs.append(f"{q}: unanswerable item should have gold_decision=abstain")
        if not it.get("verified_by"):
            errs.append(f"{q}: not human-verified")
        if docs is not None:
            for s in it.get("gold_sections", []):
                if s.split("::")[0] not in docs:
                    errs.append(f"{q}: unknown doc in gold section {s}")
                elif sections is not None and s not in sections:
                    errs.append(f"{q}: unknown section {s}")
    return errs


def summary(items: list[dict]) -> dict:
    by = Counter((i["category"], i.get("split", "?")) for i in items)
    out = {}
    for c in CATEGORIES:
        out[c] = {"dev": by[(c, "dev")], "test": by[(c, "test")], "target": TARGETS[c]}
    return out


def grouped_split(items: list[dict], dev_frac: float = 1 / 3, seed: int = 13) -> list[dict]:
    """Assign whole family_groups to dev or test, stratified by category (target 1:2).

    A group is placed by its majority category; groups are shuffled and greedily added to
    dev until the category's dev quota is reached.
    """
    rng = random.Random(seed)
    groups: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        groups[it["family_group"]].append(it)
    by_cat: dict[str, list[str]] = defaultdict(list)
    for g, its in groups.items():
        by_cat[Counter(i["category"] for i in its).most_common(1)[0][0]].append(g)
    assign: dict[str, str] = {}
    for cat, gs in sorted(by_cat.items()):
        gs = sorted(gs)
        rng.shuffle(gs)
        total = sum(len(groups[g]) for g in gs)
        quota = round(total * dev_frac)
        n = 0
        for g in gs:
            if n < quota and n + len(groups[g]) <= quota + max(1, len(groups[g]) // 2):
                assign[g] = "dev"
                n += len(groups[g])
            else:
                assign[g] = "test"
    out = []
    for it in items:
        it = dict(it)
        it["split"] = assign[it["family_group"]]
        out.append(it)
    return out


def load_benchmark(path, split: str | None = None) -> list[dict]:
    items = read_jsonl(path)
    return [i for i in items if split in (None, "all") or i.get("split") == split]


def save_benchmark(path, items: list[dict]) -> None:
    write_jsonl(path, items)
