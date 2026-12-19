"""Chunkers.

* section: section-preserving chunks of ~200-500 tokens. Chunks never cross a top-level
  section, keep heading paths, repeat a list's lead-in ("The following are prohibited:")
  in continuation chunks so conditions are not separated from the items they govern,
  and mark sub-headings inline when small sibling sections are merged.
* fixed: the B3 baseline - fixed 512-token windows with 64-token overlap over the
  linearised document, ignoring structure.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..schema import Block, Chunk, Document
from ..textutils import count_tokens, split_sentences, split_tokens


@dataclass
class _Piece:
    text: str
    block: Block
    n_tokens: int
    lead_in: str = ""   # lead-in paragraph that governs this list item


@dataclass
class _Draft:
    pieces: list[_Piece] = field(default_factory=list)
    carried_lead_in: str = ""

    @property
    def n_tokens(self) -> int:
        return sum(p.n_tokens for p in self.pieces) + (count_tokens(self.carried_lead_in) if self.carried_lead_in else 0)

    @property
    def top(self) -> str:
        hp = self.pieces[0].block.heading_path
        return hp[0] if hp else ""


def _common_prefix(paths: list[list[str]]) -> list[str]:
    if not paths:
        return []
    out = []
    for parts in zip(*paths):
        if all(p == parts[0] for p in parts):
            out.append(parts[0])
        else:
            break
    return out


def _pieces(doc: Document, max_tokens: int) -> list[_Piece]:
    pieces: list[_Piece] = []
    lead = ""
    for b in doc.blocks:
        if b.kind == "p":
            lead = b.text if b.text.rstrip().endswith(":") else ""
        n = count_tokens(b.text)
        li_lead = lead if b.kind == "li" else ""
        if n <= max_tokens:
            pieces.append(_Piece(b.text, b, n, li_lead))
            continue
        # oversize block: split on sentences, then hard-split if needed
        buf, bn = [], 0
        for s in split_sentences(b.text):
            sn = count_tokens(s)
            if sn > max_tokens:
                for a, z in split_tokens(s, max_tokens, 0):
                    pieces.append(_Piece(s[a:z], b, count_tokens(s[a:z]), li_lead))
                continue
            if bn + sn > max_tokens and buf:
                pieces.append(_Piece(" ".join(buf), b, bn, li_lead))
                buf, bn = [], 0
            buf.append(s)
            bn += sn
        if buf:
            pieces.append(_Piece(" ".join(buf), b, bn, li_lead))
    return pieces


def _render(doc: Document, draft: _Draft, idx: int, with_lead: bool) -> Chunk:
    paths = [p.block.heading_path for p in draft.pieces]
    common = _common_prefix(paths)
    lines: list[str] = []
    if with_lead and draft.carried_lead_in:
        lines.append(f"(continued) {draft.carried_lead_in}")
    prev_key = None
    for p in draft.pieces:
        key = p.block.section_key
        sub = p.block.heading_path[len(common):]
        if key != prev_key and sub:
            lines.append("[" + " > ".join(sub) + "]")
        prev_key = key
        lines.append(p.text)
    keys = list(dict.fromkeys(p.block.section_key for p in draft.pieces))
    pages = sorted({p.block.page for p in draft.pieces if p.block.page})
    text = "\n".join(lines)
    return Chunk(
        chunk_id=f"{doc.doc_id}#c{idx}", doc_id=doc.doc_id, text=text,
        header=" > ".join([doc.title] + common), section_keys=keys, n_tokens=count_tokens(text),
        pages=pages, char_start=draft.pieces[0].block.char_start,
        char_end=draft.pieces[-1].block.char_end, strategy="section",
    )


def section_chunks(doc: Document, min_tokens: int = 200, max_tokens: int = 500,
                   carry_lead_in: bool = True) -> list[Chunk]:
    pieces = _pieces(doc, max_tokens)
    if not pieces:
        return []
    # 1) pack consecutive pieces of the same section up to max_tokens
    drafts: list[_Draft] = []
    cur = _Draft()
    for p in pieces:
        same_sec = cur.pieces and cur.pieces[-1].block.section_key == p.block.section_key
        if cur.pieces and (not same_sec or cur.n_tokens + p.n_tokens > max_tokens):
            drafts.append(cur)
            carried = p.lead_in if (same_sec and carry_lead_in and p.lead_in) else ""
            cur = _Draft(carried_lead_in=carried)
        cur.pieces.append(p)
    drafts.append(cur)

    # 2) merge small neighbouring sections (sub-headings are kept inline as [markers]).
    #    Prefer merging within the same top-level section; cross top-level merges only
    #    happen when a draft is still below min_tokens.
    merged: list[_Draft] = []
    for d in drafts:
        if merged:
            prev = merged[-1]
            trial = _Draft(pieces=prev.pieces + d.pieces, carried_lead_in=prev.carried_lead_in)
            fits = (not d.carried_lead_in
                    and _render(doc, trial, 0, carry_lead_in).n_tokens <= max_tokens)
            small = prev.n_tokens < min_tokens or d.n_tokens < min_tokens
            if fits and small:
                prev.pieces.extend(d.pieces)
                continue
        merged.append(d)
    return [_render(doc, d, i, carry_lead_in) for i, d in enumerate(merged)]


def fixed_chunks(doc: Document, size: int = 512, overlap: int = 64) -> list[Chunk]:
    text = doc.full_text
    out = []
    for i, (a, z) in enumerate(split_tokens(text, size, overlap)):
        keys = list(dict.fromkeys(b.section_key for b in doc.blocks if b.char_start < z and b.char_end > a))
        pages = sorted({b.page for b in doc.blocks if b.page and b.char_start < z and b.char_end > a})
        body = text[a:z].strip()
        out.append(Chunk(chunk_id=f"{doc.doc_id}#f{i}", doc_id=doc.doc_id, text=body, header=doc.title,
                         section_keys=keys, n_tokens=count_tokens(body), pages=pages,
                         char_start=a, char_end=z, strategy="fixed"))
    return out


def chunk_corpus(docs: list[Document], cfg: dict) -> list[Chunk]:
    ch = cfg["chunking"]
    out: list[Chunk] = []
    for d in docs:
        if ch["strategy"] == "section":
            s = ch["section"]
            out.extend(section_chunks(d, s["min_tokens"], s["max_tokens"], s["carry_lead_in"]))
        elif ch["strategy"] == "fixed":
            f = ch["fixed"]
            out.extend(fixed_chunks(d, f["size_tokens"], f["overlap_tokens"]))
        else:
            raise ValueError(f"unknown chunking strategy {ch['strategy']}")
    return out
