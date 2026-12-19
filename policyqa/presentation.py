"""Public answer view: links and dates come from the corpus, never model output."""
from urllib.parse import urlsplit

from .schema import Response

DISCLAIMER = "AI-powered informational tool. Not an official William & Mary representative or decision-maker."


def official_url(value: str) -> str:
    try:
        u = urlsplit(value)
        host = (u.hostname or "").lower()
        if u.scheme == "https" and not u.username and not u.password and (
            host == "wm.edu" or host.endswith(".wm.edu") or host == "www.dhrm.virginia.gov"
        ):
            return value
    except ValueError:
        pass
    return ""


def public_answer(resp: Response, docs: dict) -> dict:
    cited = {sid for c in resp.claims for sid in c.valid_citations}
    sources = []
    for p in resp.passages:
        if p.source_id not in cited:
            continue
        d = docs[p.chunk.doc_id]
        sources.append({
            "id": p.source_id, "title": d.title, "url": official_url(d.url),
            "sections": p.chunk.section_keys, "pages": p.chunk.pages,
            "excerpt": p.chunk.text, "office": d.office,
            "effective_date": d.effective_date_raw or None,
            "updated_date": d.last_updated_raw or None,
            "reviewed_date": d.last_reviewed_raw or None,
            "retrieved_at": d.crawl_ts or None,
        })
    sections = {key: [] for key in ("direct_answer", "explanation", "next_steps")}
    for c in resp.claims:
        sections[c.section].append({"text": c.text, "citations": c.valid_citations})
    if resp.decision not in ("answer", "limited") or not resp.claims:
        sections["direct_answer"] = [{"text": resp.answer, "citations": []}]
    elif "literal_excerpt_fallback" in resp.flags:
        sections["direct_answer"] = [{"text": "I found relevant policy text, but couldn't confidently interpret it. The exact excerpt is shown below.", "citations": []}]
    elif not sections["direct_answer"]:
        for key in ("explanation", "next_steps"):
            if sections[key]:
                sections["direct_answer"].append(sections[key].pop(0))
                break
    if not sections["next_steps"]:
        text = ("Share only the non-sensitive context needed to clarify your question."
                if resp.decision == "clarify" else
                "Review the cited policy and confirm how it applies to your situation with the responsible office."
                if sources else "Consult the W&M Policy Library or the responsible university office for verified guidance.")
        sections["next_steps"] = [{"text": text, "citations": []}]
    contact = None
    if resp.contact:
        contact = {"name": resp.contact.get("name", "W&M Policy Library"),
                   "url": official_url(resp.contact.get("url", ""))}
    return {"decision": resp.decision, "answer": resp.answer, **sections,
            "sources": sources, "contact": contact, "disclaimer": DISCLAIMER,
            "limited_notice": ("Source excerpt only; please confirm its application with the responsible office."
                               if "literal_excerpt_fallback" in resp.flags else
                               "Only the supported parts of the answer are shown." if resp.decision == "limited" else None),
            "recommendation_notice": "General guidance; not an official decision.",
            "standalone_question": resp.standalone_question}
