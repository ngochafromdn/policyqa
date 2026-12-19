"""Chunk store + BM25 / dense indexes, cached on disk per chunking configuration."""
from __future__ import annotations

import hashlib
import json
import logging
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..config import resolve
from ..ingest.build_corpus import load_documents
from ..ingest.chunk import chunk_corpus
from ..schema import Chunk, Document
from ..textutils import bm25_tokenize, read_jsonl, write_jsonl

log = logging.getLogger(__name__)


def chunk_signature(cfg: dict) -> str:
    ch = cfg["chunking"]
    if ch["strategy"] == "section":
        s = ch["section"]
        sig = f"section-{s['min_tokens']}-{s['max_tokens']}-lead{int(s['carry_lead_in'])}"
    else:
        f = ch["fixed"]
        sig = f"fixed-{f['size_tokens']}-{f['overlap_tokens']}"
    return sig + f"-hdr{int(ch['prefix_heading_in_text'])}"


def _corpus_hash(cfg: dict) -> str:
    p = resolve(cfg, cfg["paths"]["corpus_file"])
    return hashlib.sha256(p.read_bytes()).hexdigest()[:10]


class CorpusIndex:
    """Holds documents, chunks, a BM25 index and (lazily) dense embeddings."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.docs: dict[str, Document] = {
            d.doc_id: d for d in load_documents(resolve(cfg, cfg["paths"]["corpus_file"]))}
        self.with_header = cfg["chunking"]["prefix_heading_in_text"]
        self.dir = resolve(cfg, cfg["paths"]["index_dir"]) / f"{chunk_signature(cfg)}-{_corpus_hash(cfg)}"
        self.dir.mkdir(parents=True, exist_ok=True)
        chunk_file = self.dir / "chunks.jsonl"
        if chunk_file.exists():
            self.chunks = [Chunk.from_dict(r) for r in read_jsonl(chunk_file)]
        else:
            self.chunks = chunk_corpus(list(self.docs.values()), cfg)
            write_jsonl(chunk_file, (c.to_dict() for c in self.chunks))
        self.by_id = {c.chunk_id: i for i, c in enumerate(self.chunks)}
        self.texts = [c.index_text(self.with_header) for c in self.chunks]
        self._bm25 = None
        self._emb: np.ndarray | None = None
        self._stemmer = None
        if cfg["retrieval"].get("bm25_stemming", False):
            import snowballstemmer
            self._stemmer = snowballstemmer.stemmer("english")

    def lexical_tokens(self, text: str) -> list[str]:
        tokens = bm25_tokenize(text)
        return self._stemmer.stemWords(tokens) if self._stemmer else tokens

    # ---------------------------------------------------------------- BM25
    @property
    def bm25(self):
        if self._bm25 is None:
            from rank_bm25 import BM25Okapi
            self._bm25 = BM25Okapi([self.lexical_tokens(t) for t in self.texts])
        return self._bm25

    def bm25_search(self, query: str, k: int) -> list[tuple[int, float]]:
        toks = self.lexical_tokens(query)
        if not toks:
            return []
        scores = self.bm25.get_scores(toks)
        order = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]

    # ---------------------------------------------------------------- dense
    def embeddings(self) -> np.ndarray:
        if self._emb is not None:
            return self._emb
        e = self.cfg["retrieval"]["embedder"]
        tag = e["model"].replace("/", "__")
        path = self.dir / f"emb-{tag}.npy"
        meta = self.dir / f"emb-{tag}.json"
        expected = {"model": e["model"], "n": len(self.chunks),
                    "passage_prefix": e.get("passage_prefix", "")}
        try:
            cached_meta = json.loads(meta.read_text())
        except (OSError, ValueError):
            cached_meta = None
        if path.exists() and cached_meta == expected:
            self._emb = np.load(path)
        else:
            model = get_embedder(e["model"], e.get("device"))
            log.info("embedding %d chunks with %s", len(self.chunks), e["model"])
            self._emb = model.encode([e.get("passage_prefix", "") + t for t in self.texts],
                                     batch_size=e["batch_size"], normalize_embeddings=True,
                                     show_progress_bar=len(self.texts) > 200, convert_to_numpy=True)
            np.save(path, self._emb)
            meta.write_text(json.dumps(expected))
        return self._emb

    def dense_search(self, query: str, k: int) -> list[tuple[int, float]]:
        e = self.cfg["retrieval"]["embedder"]
        model = get_embedder(e["model"], e.get("device"))
        q = model.encode([e.get("query_prefix", "") + query], normalize_embeddings=True, show_progress_bar=False,
                         convert_to_numpy=True)[0]
        sims = self.embeddings() @ q
        order = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in order]


@lru_cache(maxsize=4)
def get_embedder(name: str, device: str | None = None):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name, device=device)


@lru_cache(maxsize=4)
def get_cross_encoder(name: str, device: str | None = None):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(name, device=device)
