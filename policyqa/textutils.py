"""Token counting, sentence splitting, normalization and simple file IO."""
from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Iterator

_WS = re.compile(r"\s+")


def clean_ws(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).replace(" ", " ")
    return _WS.sub(" ", s).strip()


@lru_cache(maxsize=1)
def _encoder():
    """cl100k_base via tiktoken if available (records which tokenizer is used)."""
    try:
        import tiktoken
        return tiktoken.get_encoding("cl100k_base")
    except Exception:  # offline or not installed
        return None


def tokenizer_name() -> str:
    return "tiktoken/cl100k_base" if _encoder() is not None else "regex-approx"


_TOK_RE = re.compile(r"\w+|[^\w\s]")


def count_tokens(text: str) -> int:
    enc = _encoder()
    if enc is not None:
        return len(enc.encode(text, disallowed_special=()))
    return len(_TOK_RE.findall(text))


def split_tokens(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    """Return character spans of fixed-size token windows with overlap."""
    enc = _encoder()
    if enc is not None:
        ids = enc.encode(text, disallowed_special=())
        # map token index -> char offset by decoding prefixes incrementally
        offsets, pos = [], 0
        for t in ids:
            offsets.append(pos)
            pos += len(enc.decode_single_token_bytes(t).decode("utf-8", errors="ignore"))
        offsets.append(len(text))
        n = len(ids)
    else:
        spans = [m.span() for m in _TOK_RE.finditer(text)]
        offsets = [s for s, _ in spans] + [len(text)]
        n = len(spans)
    if n == 0:
        return []
    step = max(1, size - overlap)
    out, i = [], 0
    while True:
        j = min(i + size, n)
        out.append((offsets[i], offsets[j] if j < n else len(text)))
        if j >= n:
            break
        i += step
    return out


_SENT = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9\"'(\[])")


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT.split(text) if p.strip()]
    return parts or ([text.strip()] if text.strip() else [])


STOPWORDS = set("""a an the and or of to in on for by with at from as is are was were be been being
that this these those it its if then than so such any all can may must shall will would should
do does did not no i you we they he she my our your their me us them what which who whom when
where why how about into over under up down out per via""".split())

_WORD = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")


def bm25_tokenize(text: str) -> list[str]:
    toks = _WORD.findall(text.lower())
    return [t for t in toks if t not in STOPWORDS and len(t) > 1]


def norm_for_match(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return s.strip()


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")


def iter_jsonl(path: str | Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                yield json.loads(l)
