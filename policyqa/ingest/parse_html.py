"""Parse a W&M Policy Library page into metadata + heading-aware blocks."""
from __future__ import annotations

import re

from bs4 import BeautifulSoup, NavigableString, Tag

from ..schema import Block
from ..textutils import clean_ws

HEADINGS = {"h2": 1, "h3": 2, "h4": 3, "h5": 4, "h6": 5}
SKIP_TAGS = {"script", "style", "nav", "noscript", "form", "button", "iframe", "svg"}


def body_containers(soup: BeautifulSoup) -> list[Tag]:
    """div.user_content blocks that hold the policy text (not the wrapper around the h1)."""
    main = soup.find("main") or soup
    h1 = main.find("h1")
    out = []
    for d in main.find_all("div", class_="user_content"):
        if h1 is not None and h1 in d.descendants:
            continue  # outer wrapper that also contains breadcrumbs/title/metadata
        if any(d in o.descendants for o in out):
            continue  # nested inside one we already have
        out.append(d)
    return out


def parse_directory_info(soup: BeautifulSoup) -> dict[str, str]:
    """`<p id="directory_info">` holds Title / Effective Date / Responsible Office / ..."""
    p = soup.find(id="directory_info")
    meta: dict[str, str] = {}
    if p is None:
        return meta
    for span in p.find_all("span", class_="person_field_title"):
        key = clean_ws(span.get_text(" ", strip=True))
        val_parts = []
        for sib in span.next_siblings:
            if isinstance(sib, Tag) and (sib.name == "br" or "person_field_title" in (sib.get("class") or [])):
                break
            val_parts.append(sib.get_text(" ") if isinstance(sib, Tag) else str(sib))
        val = clean_ws(" ".join(val_parts)).lstrip(":").strip()
        meta[key] = val
    return meta


def _is_pseudo_heading(tag: Tag) -> bool:
    """<p><strong>Some Heading</strong></p> with no other text."""
    if tag.name != "p":
        return False
    strong = tag.find(["strong", "b"])
    if strong is None:
        return False
    full = clean_ws(tag.get_text(" "))
    st = clean_ws(strong.get_text(" "))
    return bool(full) and full == st and len(full) < 120 and not full.endswith(".")


class _Walker:
    def __init__(self, title: str):
        self.title = title
        self.stack: list[tuple[int, str]] = []
        self.blocks: list[Block] = []

    @property
    def path(self) -> list[str]:
        return [t for _, t in self.stack]

    def heading(self, level: int, text: str) -> None:
        while self.stack and self.stack[-1][0] >= level:
            self.stack.pop()
        self.stack.append((level, text))

    def add(self, text: str, kind: str) -> None:
        text = clean_ws(text)
        if text:
            self.blocks.append(Block(text=text, heading_path=self.path, kind=kind))

    def walk(self, node: Tag) -> None:
        for child in node.children:
            if isinstance(child, NavigableString):
                t = clean_ws(str(child))
                if t and node.name in ("div", "section", "article"):
                    self.add(t, "p")
                continue
            if not isinstance(child, Tag) or child.name in SKIP_TAGS:
                continue
            name = child.name
            if name in HEADINGS:
                t = clean_ws(child.get_text(" "))
                if t:
                    self.heading(HEADINGS[name], t)
            elif _is_pseudo_heading(child):
                self.heading(6, clean_ws(child.get_text(" ")))
            elif name == "p":
                self.add(child.get_text(" "), "p")
            elif name in ("ul", "ol"):
                self.list(child, depth=0, prefix="")
            elif name == "table":
                self.table(child)
            elif name in ("blockquote", "pre", "dl"):
                self.add(child.get_text(" "), "p")
            else:  # div, section, span wrappers ...
                self.walk(child)

    def list(self, lst: Tag, depth: int, prefix: str) -> None:
        ordered = lst.name == "ol"
        try:
            n = int(lst.get("start", 1))
        except ValueError:
            n = 1
        for li in lst.find_all("li", recursive=False):
            if li.get("value", "").isdigit():
                n = int(li["value"])
            own = []
            nested = []
            for c in li.children:
                if isinstance(c, Tag) and c.name in ("ul", "ol"):
                    nested.append(c)
                else:
                    own.append(c.get_text(" ") if isinstance(c, Tag) else str(c))
            label = f"{prefix}{n}." if ordered else ("-" if depth == 0 else "  " * depth + "-")
            text = clean_ws(" ".join(own))
            if text:
                self.add(f"{label} {text}", "li")
            for sub in nested:
                self.list(sub, depth + 1, prefix=f"{prefix}{n}." if ordered else prefix)
            n += 1

    def table(self, tbl: Tag) -> None:
        rows = tbl.find_all("tr")
        header = None
        for i, tr in enumerate(rows):
            cells = [clean_ws(c.get_text(" ")) for c in tr.find_all(["th", "td"])]
            if not any(cells):
                continue
            if i == 0 and tr.find("th") is not None:
                header = cells
                continue
            if header and len(header) == len(cells):
                self.add("; ".join(f"{h}: {c}" for h, c in zip(header, cells) if c), "table")
            else:
                self.add(" | ".join(cells), "table")


def parse_policy_html(html: str) -> dict:
    soup = BeautifulSoup(html, "html.parser")
    h1 = soup.find("main").find("h1") if soup.find("main") else soup.find("h1")
    page_title = clean_ws(h1.get_text(" ")) if h1 else ""
    meta = parse_directory_info(soup)
    walker = _Walker(page_title)
    for cont in body_containers(soup):
        walker.walk(cont)
    links = []
    for cont in body_containers(soup):
        for a in cont.find_all("a", href=True):
            links.append({"text": clean_ws(a.get_text(" ")), "href": a["href"]})
    return {"page_title": page_title, "meta": meta, "blocks": walker.blocks, "links": links}


# Recognise "Questions?" / contact boilerplate so it is kept but tagged.
CONTACT_RE = re.compile(r"^(questions\??|contact( us)?)$", re.I)
