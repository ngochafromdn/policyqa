"""Automatic metrics over run outputs (one record per question) joined with the benchmark.

Retrieval : section-level Recall@5, Hit@5, MRR; evidence-span Recall@5 (answerable items only)
Decisions : abstention precision/recall, false abstentions, appropriate clarifications, coverage
Citations : claim support, citation support (precision), citation coverage - scored by ONE
            post-hoc judge for every system, so B3 (no support module) is scored the same way
Efficiency: median / p95 latency, tokens, API cost
RAGAs-style diagnostics: faithfulness, answer relevancy, context precision, context recall
"""
from __future__ import annotations

import numpy as np

from ..textutils import norm_for_match

ANSWER_LIKE = {"answer", "limited", "retrieval_only"}
ABSTAIN_LIKE = {"abstain"}


# ------------------------------------------------------------------ retrieval
def _span_in(span: str, text: str, min_cov: float = 0.9) -> bool:
    s, t = norm_for_match(span), norm_for_match(text)
    if not s:
        return False
    if s in t:
        return True
    st = s.split()
    tt = set(t.split())
    return len(st) > 0 and sum(w in tt for w in st) / len(st) >= min_cov and len(st) >= 4 and \
        _longest_run(st, t.split()) >= 0.6 * len(st)


def _longest_run(a: list[str], b: list[str]) -> int:
    best = 0
    pos = {}
    for j, w in enumerate(b):
        pos.setdefault(w, []).append(j)
    for i in range(len(a)):
        for j in pos.get(a[i], []):
            k = 0
            while i + k < len(a) and j + k < len(b) and a[i + k] == b[j + k]:
                k += 1
            best = max(best, k)
    return best


def retrieval_metrics(rec: dict, item: dict, k: int = 5) -> dict | None:
    if item["gold_decision"] != "answer" or not item.get("gold_sections"):
        return None
    gold = set(item["gold_sections"])
    ret = rec.get("retrieved", [])[:k]
    covered = set()
    first = None
    for r in ret:
        hit = gold & set(r.get("section_ids", []))
        covered |= hit
        if hit and first is None:
            first = r["rank"]
    out = {"recall@k": len(covered) / len(gold), "hit@k": float(bool(covered)),
           "all@k": float(covered == gold), "mrr": 1.0 / first if first else 0.0}
    spans = item.get("evidence_spans") or []
    if spans:
        found = [any(r["doc_id"] == s["doc_id"] and _span_in(s["text"], r.get("text", "")) for r in ret)
                 for s in spans]
        out["span_recall@k"] = float(np.mean(found))
    # context precision (RAGAs-style, using gold sections as relevance labels)
    rel = [1.0 if gold & set(r.get("section_ids", [])) else 0.0 for r in ret]
    if sum(rel):
        prec = [sum(rel[: i + 1]) / (i + 1) for i in range(len(rel))]
        out["context_precision"] = float(sum(p * r for p, r in zip(prec, rel)) / sum(rel))
    else:
        out["context_precision"] = 0.0
    return out


# ------------------------------------------------------------------ decisions
def decision_table(recs: list[dict], items: dict[str, dict]) -> dict:
    tp = fp = fn = 0
    false_abst = answerable = clar_ok = clar_gold = clar_sys = covered = 0
    for r in recs:
        g = items[r["qid"]]["gold_decision"]
        d = r["decision"]
        sys_abst = d in ABSTAIN_LIKE
        if sys_abst and g == "abstain":
            tp += 1
        elif sys_abst and g != "abstain":
            fp += 1
        elif not sys_abst and g == "abstain":
            fn += 1
        if g == "answer":
            answerable += 1
            if d in ("abstain", "clarify"):
                false_abst += 1
            if d in ANSWER_LIKE:
                covered += 1
        if g == "clarify":
            clar_gold += 1
            clar_ok += d == "clarify"
        clar_sys += d == "clarify"
    p = tp / (tp + fp) if tp + fp else float("nan")
    rc = tp / (tp + fn) if tp + fn else float("nan")
    return {
        "abstain_precision": p, "abstain_recall": rc,
        "false_abstentions": false_abst,
        "false_abstention_rate": false_abst / answerable if answerable else float("nan"),
        "coverage": covered / answerable if answerable else float("nan"),
        "appropriate_clarification_rate": clar_ok / clar_gold if clar_gold else float("nan"),
        "clarification_precision": clar_ok / clar_sys if clar_sys else float("nan"),
        "n": len(recs),
    }


# ------------------------------------------------------------------ citations
class PostHocJudge:
    """Scores every system's claims with the same NLI model (independent of the system)."""

    def __init__(self, nli_model: str, entail_threshold: float = 0.5):
        from ..support.verify import _nli
        self.model, id2label = _nli(nli_model)
        lab = {v: k for k, v in id2label.items()}
        self.ent = lab["entailment"]
        self.th = entail_threshold

    def entail(self, premises: list[str], hyp: str) -> float:
        from ..support.verify import candidate_premises
        prem = candidate_premises(hyp, premises)
        if not prem:
            return 0.0
        logits = np.atleast_2d(self.model.predict([(p, hyp) for p in prem], show_progress_bar=False))
        probs = np.exp(logits - logits.max(1, keepdims=True))
        probs /= probs.sum(1, keepdims=True)
        return float(probs[:, self.ent].max())

    def score(self, rec: dict) -> dict | None:
        claims = rec.get("claims") or []
        if rec["decision"] not in ANSWER_LIKE or not claims:
            return None
        by_sid = {r["source_id"]: r.get("text", "") for r in rec.get("retrieved", [])}
        n_cited = n_sup = cit_total = cit_ok = 0
        unsupported = 0
        for c in claims:
            cites = [s for s in (c.get("valid_citations") or []) if s in by_sid]
            if cites:
                n_cited += 1
            sup = bool(cites) and self.entail([by_sid[s] for s in cites], c["text"]) >= self.th
            n_sup += sup
            unsupported += not sup
            for s in cites:
                cit_total += 1
                cit_ok += self.entail([by_sid[s]], c["text"]) >= self.th
        n = len(claims)
        return {"claim_support": n_sup / n, "citation_coverage": n_cited / n,
                "citation_support": cit_ok / cit_total if cit_total else float("nan"),
                "unsupported_claims": unsupported, "n_claims": n}


# ------------------------------------------------------------------ efficiency
def efficiency(recs: list[dict]) -> dict:
    lat = np.array([r["timings"].get("total_s", np.nan) for r in recs], dtype=float)
    it = np.array([r["usage"].get("input_tokens", 0) for r in recs], dtype=float)
    ot = np.array([r["usage"].get("output_tokens", 0) for r in recs], dtype=float)
    costs = [r["usage"].get("cost_usd") for r in recs]
    return {"latency_median_s": float(np.nanmedian(lat)) if len(lat) else float("nan"),
            "latency_p95_s": float(np.nanpercentile(lat, 95)) if len(lat) else float("nan"),
            "input_tokens_mean": float(it.mean()) if len(it) else 0.0,
            "output_tokens_mean": float(ot.mean()) if len(ot) else 0.0,
            "cost_usd_total": (float(sum(costs)) if costs and all(c is not None for c in costs) else None)}


def answer_relevancy(recs: list[dict], embed_model: str) -> list[float | None]:
    """RAGAs-style answer relevancy proxy: cosine(question, answer) with the retrieval embedder."""
    from ..retrieval.index import get_embedder
    m = get_embedder(embed_model)
    out = []
    idx = [i for i, r in enumerate(recs) if r["decision"] in ANSWER_LIKE and r["answer"].strip()]
    if idx:
        q = m.encode([recs[i]["question"] for i in idx], normalize_embeddings=True, show_progress_bar=False)
        a = m.encode([recs[i]["answer"] for i in idx], normalize_embeddings=True, show_progress_bar=False)
        sims = (q * a).sum(1)
    vals = dict(zip(idx, sims.tolist())) if idx else {}
    for i in range(len(recs)):
        out.append(vals.get(i))
    return out
