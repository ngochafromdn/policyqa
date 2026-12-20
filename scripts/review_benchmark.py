#!/usr/bin/env python
"""Review tool for the drafted benchmark candidates.

Drafted items only become benchmark items after a reviewer checks them against the
frozen corpus. This tool shows each draft next to the frozen source text, highlights the
evidence span, searches the whole corpus (for unanswerable items), and records each
reviewer's decision in their own file, so three people can work in parallel without
merge conflicts.

    python scripts/review_benchmark.py plan                    # once, then commit: split + reviewer per item
    python scripts/review_benchmark.py serve --reviewer HH     # open http://127.0.0.1:8765
    python scripts/review_benchmark.py plan-add                # split + reviewer for items drafted later
    python scripts/review_benchmark.py status                  # progress per reviewer / split / category
    python scripts/review_benchmark.py build                   # accepted items -> data/benchmark/benchmark.jsonl

Command-line review (used for the automatic verification pass; people normally use `serve`):
    python scripts/review_benchmark.py show d0001              # item + gold section text + checks
    python scripts/review_benchmark.py doc smoking             # full frozen text of one document
    python scripts/review_benchmark.py search "password share" # whole-corpus search
    python scripts/review_benchmark.py decide --reviewer AUTO --batch b1 --id d0001 --decision accept \
        --reason "..." [--edits '{"reference_answer": "..."}' | --edits -]
    python scripts/review_benchmark.py sample --n 30           # once: spot-check sample of automatic decisions

Reviewer `AUTO` marks the automatic verification pass. Its decisions are kept apart
from human ones: a human decision on an item always overrides the automatic decision.

Only the Python standard library is needed (no GPU stack, no API key).
Decisions go to data/benchmark/review/<INITIALS>.jsonl (append-only; the latest record per
item wins). Commit your own file; never edit someone else's.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import threading
import time
import webbrowser
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from policyqa.evaluation.benchmark import (  # noqa: E402  (stdlib-only module)
    CATEGORIES, DECISIONS, TARGETS, grouped_split, summary, validate)
from policyqa.textutils import norm_for_match, read_jsonl, write_jsonl  # noqa: E402

DRAFTS = "data/benchmark/drafts.jsonl"
RESERVE = "data/benchmark/drafts_reserve.jsonl"
# Later draft rounds (same status as DRAFTS). New items get a split with `plan-add`.
EXTRA_DRAFTS = ["data/benchmark/drafts_ambiguous.jsonl"]
CORPUS = "data/corpus/documents.jsonl"
RAW_DIR = "data/raw"
REVIEW_DIR = "data/benchmark/review"
OUT = "data/benchmark/benchmark.jsonl"
UI_FILE = Path(__file__).with_name("review_benchmark.html")
DEFAULT_REVIEWERS = ["HH", "FL", "HN"]

# Fields a reviewer may change. Everything else (id, split, drafted_by, verified_by) is set by the tool.
EDITABLE = ("question", "category", "family_group", "gold_decision", "reference_answer",
            "gold_sections", "evidence_spans", "applicability", "notes")
STANDARD_NOTE = "DRAFT: verify against the frozen corpus before use."
STOPWORDS = set("""a an and are as at be by can could do does did for from has have how i if in is it its
me my of on or our should so than that the their them then there these this to was we what when where
which who whom why will with would you your am any after before during about into out up down not no
w m wm william mary policy university""".split())
INITIALS = re.compile(r"^[A-Z]{2,3}$")
AUTO_REVIEWERS = {"AUTO"}       # automatic pass; never counted as human verification


# ----------------------------------------------------------------------------- corpus

class Corpus:
    """The frozen corpus, organised by document and section key (same keys as gold_sections)."""

    def __init__(self, path: Path):
        self.docs: dict[str, dict] = {}
        self.sections: dict[str, dict[str, str]] = {}
        self.full_norm: dict[str, str] = {}
        self.section_norm: dict[str, str] = {}
        self.section_tokens: dict[str, list[str]] = {}
        for d in read_jsonl(path):
            secs: dict[str, list[str]] = {}
            for b in d["blocks"]:
                key = " > ".join(b["heading_path"]) if b["heading_path"] else "(intro)"
                secs.setdefault(key, []).append(b["text"])
            joined = {k: "\n".join(v) for k, v in secs.items()}
            meta = {k: v for k, v in d.items() if k != "blocks"}
            meta["section_keys"] = list(joined)
            self.docs[d["doc_id"]] = meta
            self.sections[d["doc_id"]] = joined
            self.full_norm[d["doc_id"]] = norm_for_match("\n".join(joined.values()))
            for k, text in joined.items():
                sid = f"{d['doc_id']}::{k}"
                self.section_norm[sid] = norm_for_match(text)
                self.section_tokens[sid] = self.section_norm[sid].split()

    def all_section_ids(self) -> set[str]:
        return set(self.section_norm)

    def doc_payload(self, doc_id: str) -> dict | None:
        if doc_id not in self.docs:
            return None
        return {**self.docs[doc_id],
                "sections": [{"key": k, "text": t} for k, t in self.sections[doc_id].items()]}

    def search(self, query: str, limit: int = 40) -> list[dict]:
        """Whole-corpus keyword search. "quoted text" = exact (normalised) phrase."""
        query = query.strip()
        phrase = None
        if len(query) > 2 and query[0] == query[-1] == '"':
            phrase = norm_for_match(query[1:-1])
        terms = [t for t in norm_for_match(query).split() if t not in STOPWORDS and len(t) > 2]
        if not phrase and not terms:
            return []
        stems = {t: t[:max(4, len(t) - 2)] for t in terms}
        n_sec = len(self.section_tokens)
        # rare words (e.g. "marijuana") must outrank common ones ("use", "campus")
        idf = {t: math.log((n_sec + 1) / (1 + sum(any(w.startswith(s) for w in toks)
                                                  for toks in self.section_tokens.values()))) + 0.1
               for t, s in stems.items()}
        hits = []
        for sid, toks in self.section_tokens.items():
            if phrase:
                n = self.section_norm[sid].count(phrase)
                matched = [phrase] if n else []
                weight = float(n > 0)
            else:
                n, matched, weight = 0, [], 0.0
                for t in terms:
                    c = sum(1 for w in toks if w.startswith(stems[t]))
                    if c:
                        n += c
                        matched.append(t)
                        weight += idf[t]
            if not n:
                continue
            doc_id, key = sid.split("::", 1)
            score = round(weight * 100 + min(n, 20), 2)
            hits.append({"doc_id": doc_id, "title": self.docs[doc_id]["title"], "section": key,
                         "score": score, "matched": matched, "n_terms": len(terms) if not phrase else 1,
                         "snippet": _snippet(self.sections[doc_id][key], matched)})
        hits.sort(key=lambda h: (-h["score"], h["doc_id"], h["section"]))
        return hits[:limit]


def _snippet(text: str, matched: list[str], width: int = 220) -> str:
    low = text.lower()
    pos = min((p for p in (low.find(m[:max(4, len(m) - 2)].split()[0]) for m in matched) if p >= 0),
              default=0)
    start = max(0, pos - width // 3)
    s = text[start:start + width].replace("\n", " ")
    return ("…" if start else "") + s + ("…" if start + width < len(text) else "")


# ----------------------------------------------------------------------------- items + checks

def load_pool(drafts: Path, reserve: Path | None, extras: list[Path] | None = None) -> dict[str, dict]:
    pool: dict[str, dict] = {}
    extras = [ROOT / e for e in EXTRA_DRAFTS] if extras is None else extras
    for path, name in ((drafts, "draft"), *((e, "draft") for e in extras), (reserve, "reserve")):
        if path is None or not path.exists():
            continue
        for it in read_jsonl(path):
            if it["id"] in pool:
                raise SystemExit(f"duplicate id {it['id']} in {path}")
            pool[it["id"]] = {**it, "_pool": name}
    return pool


def tokens(q: str) -> set[str]:
    return {t for t in norm_for_match(q).split() if t not in STOPWORDS}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def item_flags(it: dict, corpus: Corpus, pool: dict[str, dict]) -> list[dict]:
    """Automatic checks. They help the reviewer look; they never replace reading the source."""
    f: list[dict] = []

    def add(level, msg):
        f.append({"level": level, "msg": msg})

    cat, dec = it.get("category"), it.get("gold_decision")
    if not str(it.get("question", "")).strip():
        add("error", "Question is empty.")
    if cat not in CATEGORIES:
        add("error", f"Unknown category {cat!r}.")
    if dec not in DECISIONS:
        add("error", f"Unknown gold decision {dec!r}.")
    expected = {"unanswerable": "abstain", "ambiguous": "clarify",
                "direct": "answer", "multi_exception": "answer"}.get(cat)
    if expected and dec != expected:
        add("warn", f"Category '{cat}' normally has gold decision '{expected}', not '{dec}'.")
    if not str(it.get("family_group", "")).strip():
        add("error", "family_group is empty.")
    golds = it.get("gold_sections") or []
    if dec == "answer":
        if not golds:
            add("error", "Answerable item has no gold section.")
        if not str(it.get("reference_answer", "")).strip():
            add("error", "Answerable item has no reference answer.")
        if not it.get("evidence_spans"):
            add("warn", "No evidence span: span Recall@5 cannot be scored for this item.")
    if cat == "multi_exception" and len(golds) < 2:
        add("info", "Multi-section/exception item with a single gold section: check that the "
                    "exception really sits in the same section.")
    if dec == "abstain" and golds:
        add("info", "Abstain item lists gold sections (fine if they are the 'near miss' text).")
    for s in golds:
        if s not in corpus.section_norm:
            add("error", f"Gold section not in the frozen corpus: {s}")
    for sp in it.get("evidence_spans") or []:
        doc_id, text = sp.get("doc_id", ""), norm_for_match(sp.get("text", ""))
        if not text:
            add("error", "Empty evidence span.")
            continue
        if doc_id not in corpus.docs:
            add("error", f"Evidence span cites unknown document {doc_id!r}.")
            continue
        in_gold = any(text in corpus.section_norm.get(s, "") for s in golds if s.startswith(doc_id + "::"))
        if in_gold:
            continue
        if text in corpus.full_norm[doc_id]:
            add("warn", f"Evidence span is in {doc_id} but not inside any gold section of that document.")
        else:
            add("error", f"Evidence span not found verbatim in {doc_id}.")
    aud = (it.get("applicability") or {}).get("audience")
    if aud not in (None, "students", "faculty_staff", "all"):
        add("error", f"Unknown audience {aud!r} (use students | faculty_staff | all | none).")
    note = str(it.get("notes", "")).replace(STANDARD_NOTE, "").strip()
    if note:
        add("info", f"Drafter's note: {note}")
    if cat == "unanswerable":
        add("info", "Search the whole corpus (right panel) before accepting: the answer must really be absent.")
    # paraphrase / leakage control
    mine = tokens(it.get("question", ""))
    fam = it.get("family_group")
    my_split = pool.get(it.get("id"), {}).get("_split")
    other_splits = {o["_split"] for o in pool.values()
                    if o.get("family_group") == fam and o["id"] != it.get("id") and o.get("_split")}
    if my_split and other_splits - {my_split}:
        add("error", f"family_group '{fam}' belongs to the {'/'.join(sorted(other_splits))} split but this item "
                     f"is in {my_split}: that would leak between dev and test. Use a different family name, "
                     "or reject this item as a duplicate.")
    for other in pool.values():
        if other["id"] == it.get("id"):
            continue
        sim = jaccard(mine, tokens(other["question"]))
        if sim >= 0.6 and other.get("family_group") != fam:
            add("warn", f"Very similar to {other['id']} (family '{other.get('family_group')}'): "
                        f"paraphrases must share a family_group, or one should be dropped.")
    return f


# ----------------------------------------------------------------------------- plan

def make_plan(pool: dict[str, dict], reviewers: list[str], seed: int) -> dict:
    """Split every item once (grouped by family, stratified by category, 1:2 dev/test) and
    give each draft a primary reviewer, balanced per split x category. Reserve items stay
    unassigned: anyone may verify one to replace a rejected draft."""
    drafts = [i for i in pool.values() if i["_pool"] == "draft"]
    reserve = [i for i in pool.values() if i["_pool"] == "reserve"]
    split_of = {i["id"]: i["split"] for i in grouped_split(drafts, seed=seed)}
    fam_split = {pool[i]["family_group"]: s for i, s in split_of.items()}
    fresh = [i for i in reserve if i["family_group"] not in fam_split]
    for i in reserve:
        if i["family_group"] in fam_split:
            split_of[i["id"]] = fam_split[i["family_group"]]
    split_of.update({i["id"]: i["split"] for i in grouped_split(fresh, seed=seed)} if fresh else {})

    rng = random.Random(seed)
    families: dict[str, list[dict]] = defaultdict(list)
    for i in drafts:
        families[i["family_group"]].append(i)
    fam_list = sorted(families)
    rng.shuffle(fam_list)
    fam_list.sort(key=lambda g: -len(families[g]))      # place big families first
    load: Counter = Counter()
    assignee: dict[str, str] = {}
    for g in fam_list:
        its = families[g]
        split = split_of[its[0]["id"]]
        cats = Counter(i["category"] for i in its)
        best = min(reviewers, key=lambda r: (sum(load[(r, split, c)] for c in cats),
                                             sum(v for (rr, *_), v in load.items() if rr == r),
                                             reviewers.index(r)))
        for i in its:
            assignee[i["id"]] = best
            load[(best, split, i["category"])] += 1
    return {"created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "seed": seed, "reviewers": reviewers,
            "note": "Created once by review_benchmark.py plan. The dev/test split is final; do not re-split.",
            "items": {iid: {"split": split_of[iid], "assignee": assignee.get(iid),
                            "pool": pool[iid]["_pool"]} for iid in sorted(pool)}}


# ----------------------------------------------------------------------------- reviews

def read_reviews(review_dir: Path) -> list[dict]:
    rows = []
    for p in sorted(review_dir.glob("*.jsonl")):
        rows.extend(read_jsonl(p))
    return rows


def latest_by_reviewer(reviews: list[dict]) -> dict[str, dict[str, dict]]:
    """item id -> reviewer -> latest record. Latest = newest timestamp; within the same second,
    the later line wins (a reviewer's decisions may be spread over several files)."""
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in reviews:
        prev = out[r["id"]].get(r["reviewer"])
        if prev is None or r["ts"] >= prev["ts"]:
            out[r["id"]][r["reviewer"]] = r
    return out


def content(it: dict) -> str:
    return json.dumps({k: it.get(k) for k in EDITABLE if k != "notes"}, sort_keys=True)


def effective(recs: dict[str, dict]) -> dict[str, dict]:
    """Human decisions override the automatic pass: if any human decided, only human records count."""
    human = {r: v for r, v in recs.items() if r not in AUTO_REVIEWERS}
    return human or recs


def item_status(recs: dict[str, dict]) -> str:
    """todo | accepted | rejected | team | conflict"""
    recs = effective(recs)
    if not recs:
        return "todo"
    decisions = {r["decision"] for r in recs.values()}
    if "team" in decisions:
        return "team"
    if decisions == {"accept"}:
        versions = {content(r["item"]) for r in recs.values()}
        return "accepted" if len(versions) == 1 else "conflict"
    if decisions == {"reject"}:
        return "rejected"
    return "conflict"


# ----------------------------------------------------------------------------- server

class App:
    def __init__(self, args):
        self.reviewer = args.reviewer
        self.pool = load_pool(ROOT / args.drafts, ROOT / args.reserve if args.reserve else None)
        self.corpus = Corpus(ROOT / args.corpus)
        self.review_dir = ROOT / args.review_dir
        self.plan = json.loads((self.review_dir / "plan.json").read_text())
        missing = set(self.pool) - set(self.plan["items"])
        if missing:
            raise SystemExit(f"{len(missing)} items are not in plan.json (e.g. {sorted(missing)[:3]}); "
                             "the pool changed after planning. Ask the team before re-planning.")
        for iid, it in self.pool.items():
            it["_split"] = self.plan["items"][iid]["split"]
        spot = self.review_dir / "spotcheck.json"
        self.spot = json.loads(spot.read_text())["items"] if spot.exists() else {}
        self.lock = threading.Lock()
        self.my_file = self.review_dir / f"{self.reviewer}.jsonl"

    def state(self) -> dict:
        latest = latest_by_reviewer(read_reviews(self.review_dir))
        items = []
        for iid, it in self.pool.items():
            recs = latest.get(iid, {})
            mine = recs.get(self.reviewer)
            auto = next((recs[r] for r in AUTO_REVIEWERS if r in recs), None)
            # start from your own last version, else the automatic pass's version, else the draft
            shown = (mine or auto or {"item": {k: it.get(k) for k in EDITABLE}})["item"]
            items.append({"id": iid, **shown, "_original": {k: it.get(k) for k in EDITABLE},
                          "_spot": self.spot.get(iid),
                          **{f"_{k}": v for k, v in self.plan["items"][iid].items()},
                          "_status": item_status(recs),
                          "_decisions": {r: {"decision": v["decision"], "reason": v.get("reason", ""),
                                             "ts": v["ts"]} for r, v in recs.items()},
                          "_flags": item_flags({"id": iid, **shown}, self.corpus, self.pool)})
        items.sort(key=lambda i: (i["_split"] != "dev", i["_pool"] != "draft",
                                  CATEGORIES.index(i["category"]) if i["category"] in CATEGORIES else 9,
                                  i["id"]))
        return {"reviewer": self.reviewer, "reviewers": self.plan["reviewers"], "targets": TARGETS,
                "categories": CATEGORIES, "decisions": DECISIONS,
                "docs": [{"doc_id": d, "title": m["title"], "section_keys": m["section_keys"]}
                         for d, m in sorted(self.corpus.docs.items())],
                "items": items}

    def record(self, body: dict) -> dict:
        iid = body.get("id")
        if iid not in self.pool:
            raise ValueError("unknown item id")
        decision = body.get("decision")
        if decision not in ("accept", "reject", "team"):
            raise ValueError("decision must be accept | reject | team")
        reason = str(body.get("reason", "")).strip()
        if decision in ("reject", "team") and not reason:
            raise ValueError("give a reason for reject / needs-team")
        edited = {k: body.get("item", {}).get(k) for k in EDITABLE}
        flags = item_flags({"id": iid, **edited}, self.corpus, self.pool)
        if decision == "accept" and any(x["level"] == "error" for x in flags):
            raise ValueError("fix the errors listed in the checks before accepting")
        original = {k: self.pool[iid].get(k) for k in EDITABLE}
        rec = {"id": iid, "reviewer": self.reviewer, "decision": decision, "reason": reason,
               "item": edited, "edited": content(edited) != content(original),
               "checks": list(body.get("checks", [])),
               "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        with self.lock:
            self.review_dir.mkdir(parents=True, exist_ok=True)
            with open(self.my_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec


def make_handler(app: App):
    html = UI_FILE.read_text(encoding="utf-8")
    raw_dir = (ROOT / RAW_DIR).resolve()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def send(self, code, body, ctype="application/json; charset=utf-8", extra=None):
            data = body if isinstance(body, bytes) else (
                body.encode() if isinstance(body, str) else json.dumps(body, ensure_ascii=False).encode())
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path == "/":
                return self.send(200, html, "text/html; charset=utf-8")
            if u.path == "/api/state":
                return self.send(200, app.state())
            if u.path == "/api/doc":
                d = app.corpus.doc_payload(q.get("id", ""))
                return self.send(200, d) if d else self.send(404, {"error": "no such document"})
            if u.path == "/api/search":
                return self.send(200, app.corpus.search(q.get("q", "")))
            if u.path.startswith("/snapshot/"):
                name = Path(u.path[len("/snapshot/"):]).name
                p = (raw_dir / name).resolve()
                if p.parent != raw_dir or not p.is_file():
                    return self.send(404, {"error": "no such snapshot"})
                ctype = "application/pdf" if p.suffix == ".pdf" else "text/html; charset=utf-8"
                # Snapshots are third-party HTML: sandbox them so they cannot call the API.
                return self.send(200, p.read_bytes(), ctype, {"Content-Security-Policy": "sandbox"})
            self.send(404, {"error": "not found"})

        def do_POST(self):
            # A custom header forces a CORS preflight, which this server never approves,
            # so other web pages cannot post decisions on the reviewer's behalf.
            if self.headers.get("X-Review-Tool") != "1":
                return self.send(403, {"error": "missing X-Review-Tool header"})
            n = int(self.headers.get("Content-Length") or 0)
            if n > 1_000_000:
                return self.send(413, {"error": "request too large"})
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                if self.path == "/api/check":
                    it = {k: body.get(k) for k in EDITABLE} | {"id": body.get("id")}
                    return self.send(200, item_flags(it, app.corpus, app.pool))
                if self.path == "/api/review":
                    return self.send(200, app.record(body))
            except ValueError as e:
                return self.send(400, {"error": str(e)})
            self.send(404, {"error": "not found"})

    return H


# ----------------------------------------------------------------------------- commands

def cmd_plan(args):
    out = ROOT / args.review_dir / "plan.json"
    if out.exists() and not args.force:
        raise SystemExit(f"{out} already exists. The split must be made once; use --force only if the "
                         "team agrees and nobody has looked at test-split outputs.")
    reviewers = args.reviewers or DEFAULT_REVIEWERS
    for r in reviewers:
        if not INITIALS.match(r):
            raise SystemExit(f"reviewer initials must be 2-3 capital letters: {r}")
    pool = load_pool(ROOT / args.drafts, ROOT / args.reserve if args.reserve else None)
    plan = make_plan(pool, reviewers, args.seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan, indent=1) + "\n")
    print(f"wrote {out}")
    print_plan(pool, plan)


def cmd_plan_add(args):
    """Give a split and reviewer to items added after planning, without touching planned items.
    An item in an existing family inherits that family's split; new families are split 1:2 among
    themselves (grouped, stratified, same seed)."""
    path = ROOT / args.review_dir / "plan.json"
    plan = json.loads(path.read_text())
    pool = load_pool(ROOT / args.drafts, ROOT / args.reserve if args.reserve else None)
    new = [pool[i] for i in sorted(pool) if i not in plan["items"]]
    if not new:
        print("plan.json already covers every item"); return
    fam_split = {pool[i]["family_group"]: v["split"] for i, v in plan["items"].items() if i in pool}
    fresh = [i for i in new if i["family_group"] not in fam_split]
    split_of = {i["id"]: fam_split[i["family_group"]] for i in new if i["family_group"] in fam_split}
    split_of.update({i["id"]: i["split"] for i in grouped_split(fresh, seed=args.seed)} if fresh else {})
    load = Counter(v["assignee"] for v in plan["items"].values() if v["assignee"])
    for it in new:
        r = min(plan["reviewers"], key=lambda x: (load[x], plan["reviewers"].index(x)))
        load[r] += 1
        plan["items"][it["id"]] = {"split": split_of[it["id"]], "assignee": r, "pool": it["_pool"],
                                   "added": time.strftime("%Y-%m-%d")}
    path.write_text(json.dumps(plan, indent=1) + "\n")
    c = Counter((split_of[i["id"]], i["category"]) for i in new)
    print(f"added {len(new)} items to {path}: " + ", ".join(f"{s}/{k}: {n}" for (s, k), n in sorted(c.items())))


def print_plan(pool, plan):
    c = Counter((v["pool"], v["split"], v["assignee"] or "-", pool[i]["category"])
                for i, v in plan["items"].items())
    reviewers = plan["reviewers"] + ["-"]
    print(f"\n{'pool':8}{'split':6}{'reviewer':9}" + "".join(f"{k[:12]:>14}" for k in CATEGORIES) + f"{'total':>8}")
    for p in ("draft", "reserve"):
        for s in ("dev", "test"):
            for r in reviewers:
                row = [c[(p, s, r, k)] for k in CATEGORIES]
                if sum(row):
                    print(f"{p:8}{s:6}{r:9}" + "".join(f"{x:>14}" for x in row) + f"{sum(row):>8}")


def cmd_status(args):
    pool = load_pool(ROOT / args.drafts, ROOT / args.reserve if args.reserve else None)
    plan = json.loads((ROOT / args.review_dir / "plan.json").read_text())
    latest = latest_by_reviewer(read_reviews(ROOT / args.review_dir))
    st = {i: item_status(latest.get(i, {})) for i in pool}
    print("Assigned drafts reviewed (any decision) per reviewer:")
    for r in plan["reviewers"]:
        mine = [i for i, v in plan["items"].items() if v["assignee"] == r]
        done = [i for i in mine if r in latest.get(i, {})]
        dev = [i for i in mine if plan["items"][i]["split"] == "dev"]
        dev_done = [i for i in dev if r in latest.get(i, {})]
        print(f"  {r}: {len(done)}/{len(mine)}  (dev {len(dev_done)}/{len(dev)})")
    print("\nAccepted items vs. targets (dev + test):")
    acc = Counter((pool[i]["category"] if not latest.get(i) else
                   next(iter(latest[i].values()))["item"]["category"], plan["items"][i]["split"])
                  for i, s in st.items() if s == "accepted")
    for k in CATEGORIES:
        dev, test = acc[(k, "dev")], acc[(k, "test")]
        print(f"  {k:16} dev {dev:3}  test {test:3}  total {dev + test:3} / {TARGETS[k]}")
    other = Counter(st.values())
    print(f"\nStatus: {dict(sorted(other.items()))}")
    for s in ("team", "conflict"):
        ids = sorted(i for i, v in st.items() if v == s)
        if ids:
            print(f"  {s}: {', '.join(ids)}")
    spotcheck_report(ROOT / args.review_dir)


def spotcheck_report(review_dir: Path) -> None:
    path = review_dir / "spotcheck.json"
    if not path.exists():
        return
    spot = json.loads(path.read_text())["items"]
    latest = latest_by_reviewer(read_reviews(review_dir))
    res = Counter()
    for iid in spot:
        recs = latest.get(iid, {})
        auto = recs.get("AUTO")
        humans = [v for r, v in recs.items() if r not in AUTO_REVIEWERS]
        if not auto or not humans:
            res["not yet checked"] += 1
            continue
        h = max(humans, key=lambda v: v["ts"])
        if h["decision"] != auto["decision"]:
            res["disagree: different decision"] += 1
        elif h["decision"] == "accept" and content(h["item"]) != content(auto["item"]):
            res["disagree: human edited the automatic version"] += 1
        else:
            res["agree"] += 1
    done = sum(v for k, v in res.items() if k != "not yet checked")
    print(f"\nHuman spot-check of the automatic pass ({len(spot)} sampled items): {dict(res)}")
    if done:
        print(f"  agreement {res['agree']}/{done} = {res['agree'] / done:.0%}")


def cmd_sample(args):
    """Draw the human spot-check sample of automatic decisions (stratified by category), once."""
    review_dir = ROOT / args.review_dir
    out = review_dir / "spotcheck.json"
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists; the sample is drawn once (use --force only if nobody has started).")
    pool = load_pool(ROOT / args.drafts, ROOT / args.reserve if args.reserve else None)
    plan = json.loads((review_dir / "plan.json").read_text())
    latest = latest_by_reviewer(read_reviews(review_dir))
    decided = sorted(i for i in pool if "AUTO" in latest.get(i, {}))
    if not decided:
        raise SystemExit("no automatic decisions yet")
    rng = random.Random(args.seed)
    by_cat = defaultdict(list)
    for i in decided:
        by_cat[latest[i]["AUTO"]["item"].get("category") or pool[i]["category"]].append(i)
    n = min(args.n, len(decided))
    quota = {c: max(1, round(n * len(v) / len(decided))) for c, v in by_cat.items()}
    picked = []
    for c in sorted(by_cat):
        ids = sorted(by_cat[c])
        rng.shuffle(ids)
        picked += ids[:quota[c]]
    rng.shuffle(picked)
    reviewers = args.reviewers or plan["reviewers"]
    items = {iid: reviewers[k % len(reviewers)] for k, iid in enumerate(sorted(picked))}
    out.write_text(json.dumps({"created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "seed": args.seed,
                               "n": len(items), "items": items}, indent=1) + "\n")
    print(f"wrote {out}: {len(items)} items " +
          str(dict(Counter(latest[i]["AUTO"]["decision"] for i in items))) + " " + str(dict(Counter(items.values()))))


def cmd_build(args):
    pool = load_pool(ROOT / args.drafts, ROOT / args.reserve if args.reserve else None)
    plan = json.loads((ROOT / args.review_dir / "plan.json").read_text())
    latest = latest_by_reviewer(read_reviews(ROOT / args.review_dir))
    corpus = Corpus(ROOT / args.corpus)
    out_items, skipped = [], Counter()
    for iid in sorted(pool):
        if pool[iid]["_pool"] == "reserve" and not args.include_reserve and iid not in (args.use or []):
            skipped["reserve (not used)"] += 1
            continue
        recs = latest.get(iid, {})
        s = item_status(recs)
        if s != "accepted":
            skipped[s] += 1
            continue
        rec = max(effective(recs).values(), key=lambda r: r["ts"])
        agree = sorted(r for r, v in recs.items()
                       if v["decision"] == "accept" and content(v["item"]) == content(rec["item"]))
        humans = [r for r in agree if r not in AUTO_REVIEWERS]
        it = {"id": iid, **{k: rec["item"].get(k) for k in EDITABLE},
              "split": plan["items"][iid]["split"],
              "drafted_by": pool[iid].get("drafted_by", "model"),
              "verified_by": agree,
              "verification": ("auto+human" if humans and len(humans) < len(agree) else
                               "human" if humans else "auto"),
              "edited_by_reviewer": any(r["edited"] for r in effective(recs).values())}
        it["notes"] = str(it.get("notes") or "").replace(STANDARD_NOTE, "").strip()
        out_items.append(it)
    out = ROOT / args.out
    write_jsonl(out, out_items)
    print(f"wrote {len(out_items)} verified items -> {out}  (not included: {dict(skipped)})")
    errs = validate(out_items, corpus.docs, corpus.all_section_ids())
    fam_splits = defaultdict(set)
    for it in out_items:
        fam_splits[it["family_group"]].add(it["split"])
    errs += [f"family_group '{g}' spans dev and test (leakage)" for g, s in fam_splits.items() if len(s) > 1]
    print("validate:", "OK" if not errs else f"{len(errs)} problems")
    for e in errs:
        print("  ", e)
    print(json.dumps(summary(out_items), indent=1))
    print("Verification:", dict(Counter(i["verification"] for i in out_items)))
    print("The split comes from plan.json. Do NOT run `benchmark_tools.py split` on this file.")


def _corpus_pool(args):
    return Corpus(ROOT / args.corpus), load_pool(ROOT / args.drafts, ROOT / args.reserve if args.reserve else None)


def cmd_show(args):
    corpus, pool = _corpus_pool(args)
    plan = json.loads((ROOT / args.review_dir / "plan.json").read_text())["items"]
    for iid in args.target:
        it = pool.get(iid)
        if not it:
            print(f"== {iid}: unknown id"); continue
        for k, v in pool.items():
            v["_split"] = plan.get(k, {}).get("split")
        print(f"==================== {iid}  ({it['_pool']}, split={plan.get(iid, {}).get('split', 'not planned yet')})")
        print(json.dumps({k: it.get(k) for k in EDITABLE}, indent=1, ensure_ascii=False))
        fam = [o["id"] for o in pool.values() if o["family_group"] == it["family_group"] and o["id"] != iid]
        if fam:
            print("same family_group:", ", ".join(fam))
        for f in item_flags(it, corpus, pool):
            print(f"[{f['level']}] {f['msg']}")
        docs = dict.fromkeys([s.split("::")[0] for s in it.get("gold_sections") or []] +
                             [sp["doc_id"] for sp in it.get("evidence_spans") or []])
        for d in docs:
            if d not in corpus.docs:
                continue
            m = corpus.docs[d]
            print(f"\n--- {d}: {m['title']} | audience={m['audience']} verified={m['audience_verified']} "
                  f"| effective={m['effective_date_raw']!r} updated={m['last_updated_raw']!r}")
            print("    sections:", " | ".join(m["section_keys"]))
            for s in it.get("gold_sections") or []:
                if s.startswith(d + "::"):
                    print(f"\n  [GOLD {s}]\n" + corpus.sections[d].get(s.split("::", 1)[1], "(missing)"))


def cmd_doc(args):
    corpus, _ = _corpus_pool(args)
    for d in args.target:
        p = corpus.doc_payload(d)
        if not p:
            print(f"== {d}: unknown document"); continue
        meta = {k: p[k] for k in ("doc_id", "title", "url", "category", "office", "audience", "audience_verified",
                                  "effective_date_raw", "last_updated_raw", "last_reviewed_raw", "next_review_raw")}
        print(json.dumps(meta, ensure_ascii=False))
        for s in p["sections"]:
            print(f"\n[{d}::{s['key']}]\n{s['text']}")


def cmd_search(args):
    corpus, _ = _corpus_pool(args)
    for h in corpus.search(" ".join(args.target), limit=args.limit):
        print(f"{h['score']:>8} {h['doc_id']}::{h['section']}  matched={h['matched']}\n         {h['snippet']}")


def cmd_decide(args):
    if not args.reviewer or not INITIALS.match(args.reviewer):
        raise SystemExit("decide needs --reviewer (e.g. AUTO)")
    args.target = args.target or []
    iid = args.id
    app = App(args)
    if args.batch:
        if not re.match(r"^[a-z0-9_-]{1,20}$", args.batch):
            raise SystemExit("--batch must be short lowercase letters/digits")
        app.my_file = app.review_dir / f"{args.reviewer}-{args.batch}.jsonl"
    if iid not in app.pool:
        raise SystemExit(f"unknown id {iid}")
    edits = {}
    if args.edits:
        raw = sys.stdin.read() if args.edits == "-" else args.edits
        try:
            edits = json.loads(raw)
        except json.JSONDecodeError as e:
            raise SystemExit(f"--edits is not valid JSON: {e}")
        bad = set(edits) - set(EDITABLE)
        if bad:
            raise SystemExit(f"--edits may only change {EDITABLE}; got {sorted(bad)}")
    if args.reviewer in AUTO_REVIEWERS and not (args.reason or "").strip():
        raise SystemExit("the automatic pass must give a reason (what was checked) for every decision")
    item = {k: app.pool[iid].get(k) for k in EDITABLE} | edits
    try:
        rec = app.record({"id": iid, "decision": args.decision, "reason": args.reason or "", "item": item,
                          "checks": ["cli"]})
    except ValueError as e:
        flags = item_flags({"id": iid, **item}, app.corpus, app.pool)
        msg = "; ".join(f"[{f['level']}] {f['msg']}" for f in flags if f["level"] == "error")
        raise SystemExit(f"NOT SAVED: {e}. {msg}")
    print(f"saved {iid}: {rec['decision']}{' (edited)' if rec['edited'] else ''} -> {app.my_file.name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["plan", "plan-add", "serve", "status", "build", "show", "doc", "search", "decide",
                                       "sample"])
    ap.add_argument("--include-reserve", action="store_true", help="build: include every accepted reserve item")
    ap.add_argument("--use", nargs="+", help="build: reserve item ids to include (e.g. replacements)")
    ap.add_argument("--n", type=int, default=30, help="sample: size of the human spot-check")
    ap.add_argument("target", nargs="*", help="show: item ids · doc: doc ids · search: query words")
    ap.add_argument("--id", help="decide: item id")
    ap.add_argument("--decision", choices=["accept", "reject", "team"], help="decide")
    ap.add_argument("--reason", help="decide: why (required for reject/team, and for the automatic pass)")
    ap.add_argument("--edits", help="decide: JSON object of changed fields, or - to read it from stdin")
    ap.add_argument("--batch", help="decide: write to <reviewer>-<batch>.jsonl (parallel batches)")
    ap.add_argument("--limit", type=int, default=15, help="search: number of hits")
    ap.add_argument("--reviewer", help="your initials, e.g. HH (serve)")
    ap.add_argument("--reviewers", nargs="+", help=f"initials for plan (default {' '.join(DEFAULT_REVIEWERS)})")
    ap.add_argument("--drafts", default=DRAFTS)
    ap.add_argument("--reserve", default=RESERVE)
    ap.add_argument("--corpus", default=CORPUS)
    ap.add_argument("--review-dir", default=REVIEW_DIR)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    if args.cmd == "plan":
        return cmd_plan(args)
    if args.cmd == "status":
        return cmd_status(args)
    if args.cmd == "plan-add":
        return cmd_plan_add(args)
    if args.cmd == "build":
        return cmd_build(args)
    if args.cmd in ("show", "doc", "search", "decide", "sample"):
        return {"show": cmd_show, "doc": cmd_doc, "search": cmd_search, "decide": cmd_decide,
                "sample": cmd_sample}[args.cmd](args)
    if not args.reviewer or not INITIALS.match(args.reviewer):
        raise SystemExit("serve needs --reviewer with your initials (2-3 capital letters), e.g. --reviewer HH")
    if not (ROOT / args.review_dir / "plan.json").exists():
        raise SystemExit("no plan.json yet: run `python scripts/review_benchmark.py plan` once and commit it")
    app = App(args)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(app))
    url = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '') else args.host}:{args.port}/"
    print(f"Reviewing as {args.reviewer}. Open {url}  (Ctrl+C to stop)")
    shown = app.my_file.relative_to(ROOT) if app.my_file.is_relative_to(ROOT) else app.my_file
    print(f"Your decisions are saved to {shown}; commit that file.")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
