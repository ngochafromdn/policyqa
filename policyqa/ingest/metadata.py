"""Metadata normalisation: dates (kept distinct and never guessed) and audience."""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import yaml

DATE_FORMATS = ["%B %d, %Y", "%b %d, %Y", "%b. %d, %Y", "%m/%d/%Y", "%Y-%m-%d", "%B %Y", "%b %Y"]


def parse_date(raw: str) -> str | None:
    """Return ISO date, or None if the value is missing or not an exact date.

    'Early 2000s' -> None (unknown dates remain unknown). Month-only dates map to day 1
    but only when the month is explicit.
    """
    raw = (raw or "").strip().rstrip(".")
    if not raw:
        return None
    raw = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", raw)
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(raw, fmt).date().isoformat()
        except ValueError:
            continue
    return None


AUDIENCE_SCOPE_PATTERNS = [
    ("students", re.compile(r"\b(all|enrolled|undergraduate|graduate)\s+students\b", re.I)),
    ("faculty_staff", re.compile(r"\b(all\s+)?(faculty|staff|employees)\b", re.I)),
]


def audience_from_title(title: str) -> list[str]:
    """Only explicit 'for Students' / 'for Faculty & Staff' style titles count as verified."""
    t = title or ""
    found = []
    if re.search(r"\bfor\s+faculty\s*(&|and)\s*staff\b|\bfor\s+(faculty|staff|employees)\b", t, re.I):
        found.append("faculty_staff")
    if re.search(r"\bfor\s+students\b", t, re.I):
        found.append("students")
    return found


def audience_from_text(text: str) -> list[str]:
    """Heuristic (unverified) audience guess from scope text. Never used for filtering."""
    found = []
    for aud, pat in AUDIENCE_SCOPE_PATTERNS:
        if pat.search(text[:2000]):
            found.append(aud)
    return found


def family_key(title: str) -> str:
    """Titles that differ only by audience belong to one family (e.g. the two AUPs)."""
    t = title.lower()
    t = re.sub(r"\bfor\s+(faculty\s*(&|and)\s*staff|faculty|staff|students|employees)\b", " ", t)
    t = re.sub(r"\bpolicy\b", " ", t)
    t = re.sub(r"[^a-z0-9]+", "-", t).strip("-")
    return t


def doc_id_from_url(url: str) -> str:
    path = urlparse(url).path.rstrip("/")
    slug = path.split("/")[-1]
    slug = re.sub(r"\.(php|html?|pdf)$", "", slug, flags=re.I)
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", slug).strip("-").lower()
    return slug or "index"


def load_overrides(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    return yaml.safe_load(p.read_text()) or {}
