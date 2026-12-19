"""Parse official policy PDFs into heading-aware blocks with page numbers.

Headings are detected from font size / boldness (PyMuPDF) plus common policy numbering
patterns ("I. Scope", "A. Exceptions", "Section 3"). Falls back to pdfplumber text with
pattern-only headings if PyMuPDF is unavailable.
"""
from __future__ import annotations

import re
import statistics

from ..schema import Block
from ..textutils import clean_ws

ROMAN = r"(?:X{0,3})(?:IX|IV|V?I{0,3})"
HEAD_PATTERNS = [
    (1, re.compile(rf"^(?:{ROMAN})\.\s+\S.{{0,100}}$")),            # I. Scope
    (1, re.compile(r"^(?:section|article|part)\s+[\dIVX]+[.:]?\s*.{0,100}$", re.I)),
    (2, re.compile(r"^[A-Z]\.\s+[A-Z].{0,100}$")),                    # A. Exceptions
]
PAGE_NOISE = re.compile(r"^(page\s+\d+(\s+of\s+\d+)?|\d+)$", re.I)


def _pattern_level(line: str) -> int | None:
    if len(line) > 110 or line.endswith((".", ",", ";")) and not re.match(rf"^{ROMAN}\.|^[A-Z]\.", line):
        return None
    for lvl, pat in HEAD_PATTERNS:
        if pat.match(line):
            # avoid treating "A. The user shall ..." long sentences as headings
            return lvl if len(line.split()) <= 12 else None
    return None


def _lines_pymupdf(data: bytes):
    import pymupdf as fitz

    doc = fitz.open(stream=data, filetype="pdf")
    lines = []
    for pno, page in enumerate(doc, start=1):
        d = page.get_text("dict")
        for b in d["blocks"]:
            for l in b.get("lines", []):
                spans = [s for s in l["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = clean_ws(" ".join(s["text"] for s in spans))
                size = max(s["size"] for s in spans)
                bold = all(("Bold" in s["font"]) or (s["flags"] & 16) for s in spans)
                lines.append({"text": text, "size": size, "bold": bold, "page": pno,
                              "y": l["bbox"][1], "x": l["bbox"][0]})
    return lines


def _lines_pdfplumber(data: bytes):
    import io

    import pdfplumber

    lines = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for pno, page in enumerate(pdf.pages, start=1):
            for t in (page.extract_text() or "").splitlines():
                t = clean_ws(t)
                if t:
                    lines.append({"text": t, "size": 0.0, "bold": False, "page": pno, "y": 0, "x": 0})
    return lines


def parse_policy_pdf(data: bytes) -> dict:
    try:
        lines = _lines_pymupdf(data)
    except Exception:
        lines = _lines_pdfplumber(data)
    lines = [l for l in lines if not PAGE_NOISE.match(l["text"])]
    if not lines:
        return {"page_title": "", "blocks": [], "n_pages": 0}
    # running headers/footers and repeated table headers: same text on >= half of the pages
    n_pages = max(l["page"] for l in lines)
    if n_pages >= 3:
        pages_of: dict[str, set[int]] = {}
        for l in lines:
            pages_of.setdefault(l["text"].lower(), set()).add(l["page"])
        rep = {t for t, ps in pages_of.items() if len(ps) >= max(2, n_pages // 2)}
        lines = [l for l in lines if l["text"].lower() not in rep]

    sizes = [l["size"] for l in lines if l["size"] > 0]
    body = statistics.median(sizes) if sizes else 0.0
    big_sizes = sorted({round(s, 1) for s in sizes if s > body * 1.15}, reverse=True)

    def level(l) -> int | None:
        t = l["text"]
        if len(t) > 110 or len(t.split()) > 14:
            return None
        if body and l["size"] > body * 1.15:
            return 1 + big_sizes.index(round(l["size"], 1)) if round(l["size"], 1) in big_sizes else 1
        pl = _pattern_level(t)
        if pl is not None:
            return pl + (len(big_sizes) if big_sizes else 0)
        if l["bold"] and not t.endswith((".", ",", ";", ":")):
            return 3 + len(big_sizes)
        return None

    title = ""
    stack: list[tuple[int, str]] = []
    blocks: list[Block] = []
    para: list[str] = []
    para_page = None

    def flush():
        nonlocal para, para_page
        if para:
            text = clean_ws(" ".join(para))
            kind = "li" if re.match(r"^(\d+[.)]|[a-z][.)]|[•\-–])\s", text) else "p"
            blocks.append(Block(text=text, heading_path=[t for _, t in stack], kind=kind, page=para_page))
        para, para_page = [], None

    prev = None
    prev_was_heading = False
    for l in lines:
        lvl = level(l)
        if lvl is not None:
            flush()
            if not title and l["page"] == 1 and (not big_sizes or round(l["size"], 1) == big_sizes[0]):
                title = l["text"]
                prev, prev_was_heading = l, False
                continue
            # a heading wrapped over several lines (e.g. a label column in a two-column table)
            if (prev_was_heading and stack and stack[-1][0] == lvl and prev["page"] == l["page"]
                    and abs(prev["x"] - l["x"]) < 12 and 0 < l["y"] - prev["y"] < (l["size"] or 10) * 2):
                stack[-1] = (lvl, clean_ws(stack[-1][1] + " " + l["text"]))
                prev = l
                continue
            while stack and stack[-1][0] >= lvl:
                stack.pop()
            stack.append((lvl, l["text"]))
            prev, prev_was_heading = l, True
            continue
        prev_was_heading = False
        new_item = re.match(r"^(\d+[.)]|[a-z][.)]|[•\-–])\s", l["text"]) is not None
        gap = prev is not None and l["page"] == prev["page"] and (l["y"] - prev["y"]) > (l["size"] or 10) * 1.9
        if para and (new_item or gap or l["page"] != para_page):
            flush()
        if para_page is None:
            para_page = l["page"]
        para.append(l["text"])
        prev = l
    flush()
    return {"page_title": title, "blocks": blocks, "n_pages": n_pages}
