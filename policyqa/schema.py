"""Data structures shared across ingestion, retrieval, generation and evaluation."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass
class Block:
    """A paragraph, list item, or table row with its position in the heading tree."""
    text: str
    heading_path: list[str]           # headings *below* the document title
    kind: str = "p"                   # p | li | table | heading
    page: Optional[int] = None        # PDF page (1-based)
    char_start: int = 0               # offsets into Document.full_text
    char_end: int = 0

    @property
    def section_key(self) -> str:
        return " > ".join(self.heading_path) if self.heading_path else "(intro)"


@dataclass
class Document:
    doc_id: str
    url: str
    title: str
    source_type: str                  # html | pdf
    category: str = ""
    office: str = ""
    audience: list[str] = field(default_factory=list)
    audience_source: str = "unknown"  # title | manual | inferred | unknown
    audience_verified: bool = False
    family: str = ""                  # policy family, e.g. "acceptable-use"
    effective_date_raw: str = ""
    effective_date: Optional[str] = None   # ISO date or None if unknown/unparseable
    last_updated_raw: str = ""
    last_updated: Optional[str] = None
    last_reviewed_raw: str = ""
    last_reviewed: Optional[str] = None
    next_review_raw: str = ""
    next_review: Optional[str] = None
    crawl_ts: str = ""
    sha256: str = ""
    snapshot_path: str = ""
    parent_url: str = ""              # for PDFs: the policy page that linked them
    blocks: list[Block] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return "\n".join(b.text for b in self.blocks)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Document":
        d = dict(d)
        d["blocks"] = [Block(**b) for b in d.get("blocks", [])]
        return cls(**d)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str                         # body text (no header)
    header: str                       # "Title > Section > Subsection"
    section_keys: list[str]           # doc-scoped section keys covered by this chunk
    n_tokens: int
    pages: list[int] = field(default_factory=list)
    char_start: int = 0
    char_end: int = 0
    strategy: str = "section"

    def index_text(self, with_header: bool = True) -> str:
        return f"{self.header}\n{self.text}" if with_header and self.header else self.text

    @property
    def section_ids(self) -> list[str]:
        return [f"{self.doc_id}::{k}" for k in self.section_keys]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(**d)


@dataclass
class Passage:
    """A retrieved chunk with scores, as shown to the generator."""
    chunk: Chunk
    score: float
    rank: int
    scores: dict[str, float] = field(default_factory=dict)
    source_id: str = ""               # S1..S5 label in the prompt


@dataclass
class Claim:
    text: str
    citations: list[str]              # source ids, e.g. ["S1"]
    valid_citations: list[str] = field(default_factory=list)
    supported: Optional[bool] = None
    contradicted: bool = False
    support_scores: dict[str, float] = field(default_factory=dict)
    section: str = "direct_answer"  # direct_answer | explanation | next_steps


@dataclass
class Response:
    question: str
    system: str
    decision: str                     # answer | clarify | abstain | limited | retrieval_only
    answer: str
    claims: list[Claim] = field(default_factory=list)
    passages: list[Passage] = field(default_factory=list)
    retrieved_ids: list[str] = field(default_factory=list)
    clarifying_question: str = ""
    contact: dict[str, str] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    usage: dict[str, Any] = field(default_factory=dict)
    raw_generation: str = ""
    standalone_question: str = ""

    def to_record(self) -> dict:
        return {
            "question": self.question,
            "standalone_question": self.standalone_question,
            "system": self.system,
            "decision": self.decision,
            "answer": self.answer,
            "clarifying_question": self.clarifying_question,
            "claims": [asdict(c) for c in self.claims],
            "retrieved": [
                {"rank": p.rank, "chunk_id": p.chunk.chunk_id, "doc_id": p.chunk.doc_id,
                 "section_ids": p.chunk.section_ids, "score": p.score, "scores": p.scores,
                 "source_id": p.source_id, "header": p.chunk.header, "pages": p.chunk.pages,
                 "text": p.chunk.text}
                for p in self.passages
            ],
            "retrieved_ids": self.retrieved_ids,
            "contact": self.contact,
            "flags": self.flags,
            "timings": self.timings,
            "usage": self.usage,
            "raw_generation": self.raw_generation,
        }
