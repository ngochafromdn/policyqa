"""BM25 / dense / hybrid (RRF) retrieval, applicability filtering, cross-encoder reranking."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from ..schema import Chunk, Passage
from ..textutils import count_tokens, split_sentences
from .applicability import (Applicability, check_conflicts, check_dates, filter_candidates,
                            question_audience, question_year, doc_matches_audience)
from .index import CorpusIndex, get_cross_encoder


def rrf_fuse(rankings: list[list[tuple[int, float]]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: score(d) = sum_r 1 / (k + rank_r(d))."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, (i, _) in enumerate(ranking, start=1):
            fused[i] = fused.get(i, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda x: -x[1])


def rerank_windows(chunk: Chunk, with_header: bool, window_tokens: int | None) -> list[str]:
    """Split a chunk into overlapping ~window_tokens pieces for the cross-encoder (MaxP).

    Cross-encoders read at most 512 tokens, so the end of a long chunk (e.g. item 6 of the
    faculty/staff AUP) would otherwise be truncated away. Each window keeps the chunk header.
    """
    head = f"{chunk.header}\n" if with_header and chunk.header else ""
    if not window_tokens or chunk.n_tokens <= window_tokens:
        return [head + chunk.text]
    units = []
    for line in chunk.text.split("\n"):
        line = line.strip()
        if not line:
            continue
        units.extend(split_sentences(line) if count_tokens(line) > window_tokens else [line])
    sizes = [count_tokens(u) for u in units]
    out, i = [], 0
    while i < len(units):
        j, n = i, 0
        while j < len(units) and (n + sizes[j] <= window_tokens or j == i):
            n += sizes[j]
            j += 1
        out.append(head + "\n".join(units[i:j]))
        if j >= len(units):
            break
        i = j - 1 if j - 1 > i else j          # one unit of overlap between windows
    return out


@dataclass
class RetrievalResult:
    passages: list[Passage]
    applicability: Applicability
    timings: dict[str, float] = field(default_factory=dict)
    best_rerank: float | None = None


class Retriever:
    def __init__(self, index: CorpusIndex, cfg: dict):
        self.index = index
        self.r = cfg["retrieval"]

    def retrieve(self, query: str) -> RetrievalResult:
        r, idx, t = self.r, self.index, {}
        n = r["candidates_per_retriever"]
        t0 = time.perf_counter()
        per: dict[int, dict[str, float]] = {}
        if r["mode"] in ("bm25", "hybrid"):
            bm = idx.bm25_search(query, n)
            for i, s in bm:
                per.setdefault(i, {})["bm25"] = s
        if r["mode"] in ("dense", "hybrid"):
            de = idx.dense_search(query, n)
            for i, s in de:
                per.setdefault(i, {})["dense"] = s
        if r["mode"] == "bm25":
            cands = bm
        elif r["mode"] == "dense":
            cands = de
        elif r["mode"] == "hybrid":
            cands = rrf_fuse([bm, de], r["rrf_k"])
            for i, s in cands:
                per[i]["rrf"] = s
        else:
            raise ValueError(r["mode"])
        t["retrieve_s"] = time.perf_counter() - t0

        app = Applicability()
        if r["filters"]["enabled"]:
            app.audience = question_audience(query)
            app.year = question_year(query)
            cands = filter_candidates(cands, idx.chunks, idx.docs, app)
            # Optional laptop-profile tie-breaker: favor explicitly matching scope,
            # while retaining unknown-audience sources. Research baselines default to 1.
            boost = r.get("verified_audience_boost", 1.0)
            if app.audience and boost > 1:
                adjusted = []
                for i, score in cands:
                    doc = idx.docs[idx.chunks[i].doc_id]
                    match = doc_matches_audience(doc, app.audience)
                    value = score * boost if match is True and "all" not in doc.audience else score
                    per[i]["audience_adjusted"] = value
                    adjusted.append((i, value))
                cands = sorted(adjusted, key=lambda entry: -entry[1])

        best = None
        if r["reranker"]["enabled"] and cands:
            t1 = time.perf_counter()
            pool = cands[: r["reranker"]["rerank_top_n"]]
            ce = get_cross_encoder(r["reranker"]["model"], r["embedder"].get("device"))
            win = r["reranker"].get("window_tokens")
            pairs, owner = [], []
            for j, (i, _) in enumerate(pool):
                for w in rerank_windows(idx.chunks[i], idx.with_header, win):
                    pairs.append((query, w))
                    owner.append(j)
            raw = ce.predict(pairs, batch_size=32, show_progress_bar=False)
            scores = [float("-inf")] * len(pool)
            for j, sc in zip(owner, raw):          # chunk score = best window (MaxP)
                scores[j] = max(scores[j], float(sc))
            for (i, _), s in zip(pool, scores):
                per[i]["rerank"] = float(s)
            cands = sorted(((i, float(s)) for (i, _), s in zip(pool, scores)), key=lambda x: -x[1])
            best = cands[0][1] if cands else None
            t["rerank_s"] = time.perf_counter() - t1

        passages = []
        for rank, (i, s) in enumerate(cands[: r["top_k"]], start=1):
            passages.append(Passage(chunk=idx.chunks[i], score=s, rank=rank, scores=per.get(i, {}),
                                    source_id=f"S{rank}"))
        if r["filters"]["enabled"]:
            if r["filters"].get("clarify_on_audience_conflict", True):
                check_conflicts(passages, idx.docs, app, r["filters"].get("clarify_top_n", 1))
            check_dates(passages, idx.docs, app)
        app.flags = list(dict.fromkeys(app.flags))
        return RetrievalResult(passages, app, t, best)
