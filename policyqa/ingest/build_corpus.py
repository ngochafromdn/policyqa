"""Snapshots -> Documents (cleaned, de-duplicated, with verified metadata) + manifest."""
from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import Counter
from pathlib import Path

from ..schema import Document
from ..textutils import count_tokens, norm_for_match, read_jsonl, tokenizer_name, write_jsonl
from .metadata import (audience_from_text, audience_from_title, doc_id_from_url, family_key,
                       load_overrides, parse_date)
from .parse_html import parse_policy_html
from .parse_pdf import parse_policy_pdf

log = logging.getLogger(__name__)


def _dates(meta: dict[str, str]) -> dict:
    """Effective / last-updated / last-reviewed / next-review are kept as separate fields."""
    out = {"effective_date_raw": "", "last_updated_raw": "", "last_reviewed_raw": "", "next_review_raw": ""}
    for k, v in meta.items():
        kl = k.lower()
        if "effective" in kl:
            out["effective_date_raw"] = v
        elif "next" in kl and "review" in kl:
            out["next_review_raw"] = v
        elif "review" in kl:
            out["last_reviewed_raw"] = v
        elif "updated" in kl or "revis" in kl:
            out["last_updated_raw"] = v
    out["effective_date"] = parse_date(out["effective_date_raw"])
    out["last_updated"] = parse_date(out["last_updated_raw"])
    out["last_reviewed"] = parse_date(out["last_reviewed_raw"])
    out["next_review"] = parse_date(out["next_review_raw"])
    return out


def _pdf_title(link_text: str) -> str:
    """Use the W&M page's link text ("USE OF ... POLICY (PDF)") as the PDF's title."""
    t = re.sub(r"\(pdf\)|\bpdf\b|download|click here", "", link_text or "", flags=re.I).strip(" -:|")
    if len(t) < 6:
        return ""
    if t.isupper():
        small = {"of", "and", "the", "for", "to", "in", "on", "a", "an", "or"}
        t = " ".join(w.lower() if i and w.lower() in small else w.capitalize() for i, w in enumerate(t.split()))
    return t


def _unique_id(base: str, used: set[str]) -> str:
    i, cand = 2, base
    while cand in used:
        cand, i = f"{base}-{i}", i + 1
    used.add(cand)
    return cand


def build_corpus(cfg: dict, raw_dir: Path, crawl_log: Path, out_docs: Path, out_manifest: Path,
                 overrides_path: Path | None = None) -> list[Document]:
    entries = read_jsonl(crawl_log)
    ing = cfg["ingest"]
    overrides = load_overrides(overrides_path) if overrides_path else {}
    exclusions: list[dict] = []
    excl_file = Path(crawl_log).with_name("crawl_exclusions.jsonl")
    if excl_file.exists():
        exclusions.extend({**e, "stage": "crawl"} for e in read_jsonl(excl_file))

    docs: list[Document] = []
    used: set[str] = set()
    by_url: dict[str, Document] = {}
    for e in sorted(entries, key=lambda e: (e["kind"] != "html", e["url"])):
        data = (Path(raw_dir) / e["snapshot"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != e["sha256"]:
            raise ValueError(f"snapshot hash mismatch for {e['url']}")
        if e["kind"] == "html":
            parsed = parse_policy_html(data.decode("utf-8", errors="replace"))
            meta = parsed["meta"]
            title = meta.get("Title") or parsed["page_title"]
            doc = Document(
                doc_id=_unique_id(doc_id_from_url(e["url"]), used), url=e["url"], title=title,
                source_type="html", category=e.get("category", ""),
                office=meta.get("Responsible Office", ""), crawl_ts=e["crawl_ts"],
                sha256=e["sha256"], snapshot_path=e["snapshot"], blocks=parsed["blocks"],
                **_dates(meta),
            )
        else:
            parsed = parse_policy_pdf(data)
            parent = by_url.get(e.get("parent_url", ""))
            title = _pdf_title(e.get("link_text", "")) or parsed["page_title"] or doc_id_from_url(e["url"])
            doc = Document(
                doc_id=_unique_id(doc_id_from_url(e["url"]), used), url=e["url"], title=title,
                source_type="pdf", category=e.get("category", ""),
                office=parent.office if parent else "", crawl_ts=e["crawl_ts"],
                sha256=e["sha256"], snapshot_path=e["snapshot"], parent_url=e.get("parent_url", ""),
                blocks=parsed["blocks"],
            )
        by_url[e["url"]] = doc
        docs.append(doc)

    # ---- cross-document boilerplate (navigation/contact footers repeated across pages)
    df = Counter()
    for d in docs:
        df.update({norm_for_match(b.text) for b in d.blocks})
    thresh = max(ing["boilerplate_min_docs"], int(ing["boilerplate_min_frac"] * len(docs)))
    boiler = {t for t, c in df.items() if c >= thresh and t}
    removed_boiler = Counter()
    for d in docs:
        keep = []
        for b in d.blocks:
            key = norm_for_match(b.text)
            if key in boiler:
                removed_boiler[b.text[:120]] += 1
            elif len(b.text) >= ing["min_block_chars"]:
                keep.append(b)
        d.blocks = keep

    # ---- exact duplicate documents, stub pages
    final: list[Document] = []
    seen_text: dict[str, str] = {}
    for d in docs:
        h = hashlib.sha256(norm_for_match(d.full_text).encode()).hexdigest()
        ntok = count_tokens(d.full_text)
        if h in seen_text:
            exclusions.append({"url": d.url, "reason": "duplicate_document", "duplicate_of": seen_text[h], "stage": "ingest"})
            continue
        if ntok == 0 and d.source_type == "pdf":
            exclusions.append({"url": d.url, "reason": "pdf_no_extractable_text (scanned; OCR not applied)",
                               "stage": "ingest"})
            continue
        if ntok < ing["min_doc_tokens"]:
            exclusions.append({"url": d.url, "reason": f"stub_page ({ntok} tokens)", "stage": "ingest",
                               "text": d.full_text[:300]})
            continue
        seen_text[h] = d.url
        final.append(d)

    # ---- audience, family, overrides; character offsets
    for d in final:
        title_aud = audience_from_title(d.title)
        if title_aud:
            d.audience, d.audience_source, d.audience_verified = title_aud, "title", True
        else:
            guess = audience_from_text(d.full_text)
            d.audience, d.audience_source, d.audience_verified = guess, ("inferred" if guess else "unknown"), False
        d.family = family_key(d.title)
        ov = overrides.get(d.doc_id)
        if ov:
            if "audience" in ov:
                d.audience, d.audience_source, d.audience_verified = list(ov["audience"]), "manual", True
            for k in ("family", "office", "title"):
                if ov.get(k):
                    setattr(d, k, ov[k])
            for k in ("effective_date", "last_updated", "last_reviewed"):
                if k in ov:
                    setattr(d, k, ov[k])
        pos = 0
        for b in d.blocks:
            b.char_start, b.char_end = pos, pos + len(b.text)
            pos = b.char_end + 1

    write_jsonl(out_docs, (d.to_dict() for d in final))
    manifest = {
        "tokenizer": tokenizer_name(),
        "n_documents": len(final),
        "n_tokens": sum(count_tokens(d.full_text) for d in final),
        "documents": [
            {"doc_id": d.doc_id, "url": d.url, "title": d.title, "category": d.category,
             "source_type": d.source_type, "sha256": d.sha256, "crawl_ts": d.crawl_ts,
             "office": d.office, "audience": d.audience, "audience_source": d.audience_source,
             "effective_date_raw": d.effective_date_raw, "last_updated_raw": d.last_updated_raw,
             "last_reviewed_raw": d.last_reviewed_raw, "next_review_raw": d.next_review_raw,
             "n_blocks": len(d.blocks),
             "n_tokens": count_tokens(d.full_text)}
            for d in final
        ],
        "boilerplate_removed": [{"text": t, "occurrences": c} for t, c in removed_boiler.most_common()],
        "exclusions": exclusions,
    }
    Path(out_manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(out_manifest).write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    log.info("corpus: %d docs, %d exclusions", len(final), len(exclusions))
    return final


def load_documents(path: Path) -> list[Document]:
    return [Document.from_dict(r) for r in read_jsonl(path)]
