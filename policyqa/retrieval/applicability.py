"""Audience / date applicability.

Filters are applied only when BOTH the question states the attribute AND the document's
metadata for it is verified. If the question is silent but the top evidence comes from
policy variants that differ by verified audience (e.g. the two Acceptable Use Policies),
the system asks a clarifying question instead of guessing.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from ..schema import Document, Passage

# Audience is read only from cues about *who is asking / who the rule is for*
# ("as a student", "can faculty ..."), not from any mention of the word: in
# "Can faculty share student records?" the audience is faculty, not students.
_STU = r"(students?|undergrad(uate)?s?|grad(uate)? students?)"
_FAC = r"(faculty( members?)?|staff( members?)?|employees?|professors?|instructors?|lecturers?|adjuncts?|faculty (and|&|or) staff)"
_MODAL = r"(can|may|must|should|are|is|allowed|permitted|required|need)"
AUDIENCE_PATTERNS = {
    "students": re.compile(
        rf"\b(i am|i'm|im|as) an? ({_STU}|freshman|sophomore|junior|senior)\b|\bfor {_STU}\b|\bstudent (acceptable|handbook|code)\b|"
        rf"\b{_MODAL} {_STU}\b|\b{_STU} {_MODAL}\b|^{_STU}\b|\b(a|any) {_STU} who\b|\bmy (dorm|roommate|major|professor)\b", re.I),
    "faculty_staff": re.compile(
        rf"\b(i am|i'm|im|as) (an? |on (the )?)?({_FAC})\b|\bfor {_FAC}\b|\b{_MODAL} {_FAC}\b|\b{_FAC} {_MODAL}\b|"
        rf"^{_FAC}\b|\b(faculty|staff) members?\b|\bfaculty\s*(and|&|or)\s*staff\b|"
        rf"\bi (teach|work (at|for))\b|\bmy (supervisor|students|department chair)\b", re.I),
}

YEAR_RE = re.compile(r"\b(19[89]\d|20[0-4]\d)\b")
PAST_CUE = re.compile(r"\b(in|during|as of|back in|before|prior to|until)\s+(19[89]\d|20[0-4]\d)\b", re.I)


def question_audience(q: str) -> set[str]:
    """Return {'students'} or {'faculty_staff'}; empty when absent or contradictory."""
    found = {a for a, p in AUDIENCE_PATTERNS.items() if p.search(q.strip())}
    return found if len(found) == 1 else set()


def question_year(q: str) -> int | None:
    m = PAST_CUE.search(q)
    return int(m.group(2)) if m else None


def _year(iso: str | None) -> int | None:
    return date.fromisoformat(iso).year if iso else None


@dataclass
class Applicability:
    audience: set[str] = field(default_factory=set)
    year: int | None = None
    filtered_out: list[str] = field(default_factory=list)
    clarify: str = ""
    flags: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)   # passed to the generator


def doc_matches_audience(doc: Document, aud: set[str]) -> bool | None:
    """True/False when verified metadata decides it; None when it cannot be decided."""
    if not doc.audience_verified or not doc.audience:
        return None
    if "all" in doc.audience:
        return True
    return bool(set(doc.audience) & aud)


def filter_candidates(cands: list[tuple[int, float]], chunks, docs: dict[str, Document],
                      app: Applicability) -> list[tuple[int, float]]:
    if not app.audience:
        return cands
    out = []
    for i, s in cands:
        ok = doc_matches_audience(docs[chunks[i].doc_id], app.audience)
        if ok is False:
            app.filtered_out.append(chunks[i].chunk_id)
        else:
            out.append((i, s))
    if app.filtered_out:
        app.flags.append("audience_filter_applied")
    return out


def check_conflicts(passages: list[Passage], docs: dict[str, Document], app: Applicability,
                    top_n: int = 1) -> None:
    """Clarify when the top-ranked evidence belongs to a policy family whose versions differ by
    verified audience (e.g. the two Acceptable Use Policies) and the question names no audience.

    Only the `top_n` highest-ranked passages count: a variant policy that merely appears lower
    in the list is not what the question is about (dev runs showed rank-5 Acceptable Use hits
    triggering clarification on unrelated questions).

    The sibling version does not have to be retrieved: the family is looked up in the whole
    corpus, so a question answered by only the student AUP still triggers clarification.
    """
    if app.audience:
        return
    variants: dict[str, dict[str, tuple[str, ...]]] = {}
    for d in docs.values():
        if d.audience_verified and d.audience and d.family:
            variants.setdefault(d.family, {})[d.title] = tuple(sorted(d.audience))
    pretty = {"students": "a student", "faculty_staff": "faculty or staff", "all": "anyone"}
    for p in passages[:top_n]:
        d = docs[p.chunk.doc_id]
        fam = variants.get(d.family) if d.audience_verified else None
        if fam and len(set(fam.values())) > 1:
            opts = sorted({pretty.get(a, a) for auds in fam.values() for a in auds})
            app.clarify = (f"Different versions of this policy apply to different groups "
                           f"({'; '.join(sorted(fam))}). Are you asking as {' or as '.join(opts)}?")
            app.flags.append("clarify_audience")
            return


def check_dates(passages: list[Passage], docs: dict[str, Document], app: Applicability) -> None:
    """Questions about a past year: flag when only a later version is in the corpus."""
    if app.year is None:
        return
    for d in {p.chunk.doc_id: docs[p.chunk.doc_id] for p in passages}.values():
        upd = _year(d.last_updated) or _year(d.last_reviewed)
        eff = _year(d.effective_date)
        if upd and upd > app.year:
            app.flags.append("date_mismatch")
            app.notes.append(f"'{d.title}' was last updated {d.last_updated or d.last_reviewed}; only the "
                             f"current version is available, so it may differ from the version in effect in {app.year}.")
        elif eff and eff > app.year:
            app.flags.append("date_mismatch")
            app.notes.append(f"'{d.title}' took effect {d.effective_date}, after {app.year}.")
        elif not upd and not eff:
            app.flags.append("date_unknown")
            app.notes.append(f"'{d.title}' has no exact effective/update date on record "
                             f"(listed as '{d.effective_date_raw or 'unknown'}'), so applicability in {app.year} cannot be confirmed.")
