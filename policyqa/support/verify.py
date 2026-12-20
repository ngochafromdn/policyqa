"""Support checks: citation-ID validation and claim-vs-cited-passage verification.

Methods
* nli : pretrained NLI cross-encoder (no task-specific training). NLI models are trained on
        short premises, so cited passages are cut into 1- and 3-sentence/list-item windows; the
        windows with the most word overlap with the claim are scored, plus one window joining
        the claim's best-matching sentences across all cited passages (claims that combine an
        item with its lead-in or two sources). Supported if max P(entail) >= threshold.
* minicheck : MiniCheck grounding classifier (Tang et al., 2024) on each whole cited passage,
        prefixed with its policy/section heading and cut into ~350-word chunks, plus one premise
        joining all cited passages. Supported if max P(supported) >= minicheck_threshold.
        On dev claims labelled by an independent LLM it kept 0.85 of supported claims vs 0.73
        for the windowed NLI check, while catching as many unsupported ones (0.73 vs 0.71).
* llm : the generator model judges each (claim, cited passages) pair.
* none: only citation-ID validation.
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np

from ..generation.llm import LLM, parse_json
from ..generation.prompts import SUPPORT_JUDGE_SYSTEM
from ..schema import Claim, Passage
from ..textutils import bm25_tokenize, count_tokens, split_sentences

CITE_RE = re.compile(r"\[(S\d+)\]")


def strip_citations(text: str) -> str:
    return CITE_RE.sub("", text).strip()


def validate_citations(claims: list[Claim], passages: list[Passage]) -> list[str]:
    """Keep only citation ids that were actually supplied; return list of invalid ids."""
    valid = {p.source_id for p in passages}
    bad = []
    for c in claims:
        ids = list(dict.fromkeys(c.citations + CITE_RE.findall(c.text)))
        c.valid_citations = [i for i in ids if i in valid]
        bad.extend(i for i in ids if i not in valid)
        c.text = strip_citations(c.text)
    return bad


def _units(text: str) -> list[str]:
    """Lines (list items keep their own line), then sentences within each line."""
    out = []
    for line in text.split("\n"):
        line = line.strip()
        if line:
            out.extend(split_sentences(line))
    return out


def _windows(text: str, max_tokens: int = 200, sizes: tuple[int, ...] = (1, 3)) -> list[str]:
    """Short premises: NLI models trained on sentence pairs lose accuracy on long premises,
    so each passage becomes sliding windows of 1 and 3 consecutive sentences/list items."""
    units = _units(text)
    if not units:
        return []
    out = []
    for k in sizes:
        for i in range(0, max(1, len(units) - k + 1)):
            w = " ".join(units[i:i + k])
            if count_tokens(w) > max_tokens and k > 1:
                continue
            out.append(w)
    return list(dict.fromkeys(out))


def candidate_premises(claim: str, texts: list[str], top_n: int = 8) -> list[str]:
    """Short windows from the cited passages, ranked by word overlap with the claim (top_n),
    plus one window joining the best sentences across passages (multi-source claims)."""
    qt = set(bm25_tokenize(claim))
    wins = [w for t in texts for w in _windows(t)]
    wins.sort(key=lambda w: -len(qt & set(bm25_tokenize(w))))
    prem = wins[:top_n]
    best = _best_sentences(claim, texts)   # joins evidence spread over items / passages
    if best and best not in prem:
        prem.append(best)
    return prem


def best_source_sentence(claim: str, texts: list[str], min_overlap: int = 2,
                         min_frac: float = 0.5) -> tuple[int, str] | None:
    """Verbatim sentence/list item from the cited texts that best matches the claim, or None
    when none shares enough content words with it (index of the text, sentence)."""
    qt = set(bm25_tokenize(claim))
    if not qt:
        return None
    best = None
    for ti, t in enumerate(texts):
        for u in _units(t):
            ov = len(qt & set(bm25_tokenize(u)))
            if best is None or ov > best[0]:
                best = (ov, ti, u)
    if best is None or best[0] < min_overlap or best[0] < min_frac * len(qt):
        return None
    return best[1], best[2]


def _best_sentences(claim: str, texts: list[str], k: int = 4) -> str:
    qt = set(bm25_tokenize(claim))
    sents = [s for t in texts for s in _units(t)]
    sents.sort(key=lambda s: -len(qt & set(bm25_tokenize(s))))
    return " ".join(sents[:k])


def _word_chunks(text: str, words: int = 350, stride: int = 300) -> list[str]:
    w = text.split()
    return [" ".join(w[i:i + words]) for i in range(0, max(1, len(w)), stride)] or [text]


def minicheck_premises(passages: list[Passage]) -> list[str]:
    prem = [f"{p.chunk.header}: {ch}" for p in passages for ch in _word_chunks(p.chunk.text)]
    if len(passages) > 1:
        prem.append(" ".join(f"{p.chunk.header}: {p.chunk.text}" for p in passages))
    return prem


@lru_cache(maxsize=2)
def _minicheck(name: str):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return AutoTokenizer.from_pretrained(name), AutoModelForSequenceClassification.from_pretrained(name).eval().to(dev), dev


@lru_cache(maxsize=2)
def _nli(name: str):
    from sentence_transformers import CrossEncoder
    m = CrossEncoder(name)
    id2label = {int(k): v.lower() for k, v in m.model.config.id2label.items()}
    return m, id2label


class SupportChecker:
    def __init__(self, scfg: dict, llm: LLM | None = None):
        self.s = scfg
        self.llm = llm

    def check(self, claims: list[Claim], passages: list[Passage]) -> list:
        calls = []
        by_id = {p.source_id: p for p in passages}
        method = self.s["method"]
        if method == "none":
            return calls
        for c in claims:
            texts = [by_id[i].chunk.text for i in c.valid_citations]
            if not texts:
                c.supported = False
                continue
            if method == "minicheck":
                self._minicheck_claim(c, [by_id[i] for i in c.valid_citations])
            elif method == "nli":
                self._nli_claim(c, texts)
            elif method == "llm":
                calls.append(self._llm_claim(c, texts))
            else:
                raise ValueError(method)
        return calls

    def _nli_claim(self, c: Claim, texts: list[str]) -> None:
        model, id2label = _nli(self.s["nli_model"])
        prem = candidate_premises(c.text, texts, self.s.get("nli_top_windows", 8))
        if not prem:
            c.supported = False
            return
        logits = model.predict([(p, c.text) for p in prem], show_progress_bar=False)
        logits = np.atleast_2d(logits)
        probs = np.exp(logits - logits.max(1, keepdims=True))
        probs /= probs.sum(1, keepdims=True)
        lab = {v: k for k, v in id2label.items()}
        ent = probs[:, lab["entailment"]]
        con = probs[:, lab["contradiction"]]
        c.support_scores = {"entail_max": float(ent.max()), "contradict_max": float(con.max())}
        c.supported = bool(ent.max() >= self.s["entail_threshold"])
        c.contradicted = bool(not c.supported and con.max() >= self.s["contradict_threshold"])

    def _minicheck_claim(self, c: Claim, passages: list[Passage]) -> None:
        import torch
        tok, model, dev = _minicheck(self.s["minicheck_model"])
        prem = minicheck_premises(passages)
        with torch.no_grad():
            enc = tok(prem, [c.text] * len(prem), truncation="only_first", max_length=512,
                      padding=True, return_tensors="pt").to(dev)
            p = torch.softmax(model(**enc).logits, -1)[:, 1]
        c.support_scores = {"minicheck_max": float(p.max())}
        c.supported = bool(p.max() >= self.s.get("minicheck_threshold", 0.5))
        c.contradicted = False

    def _llm_claim(self, c: Claim, texts: list[str]):
        user = "PASSAGE:\n" + "\n---\n".join(texts) + f"\n\nCLAIM: {c.text}\n"
        r = self.llm.complete(SUPPORT_JUDGE_SYSTEM, user, json_mode=True, max_tokens=50)
        v = (parse_json(r.text) or {}).get("verdict", "not_supported")
        c.supported = v == "supported"
        c.contradicted = v == "contradicted"
        c.support_scores = {"llm_verdict": v}
        return r
