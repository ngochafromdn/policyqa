"""Allowlisted crawler for the W&M Policy Library.

Network step only: it fetches pages/PDFs, stores immutable snapshots named by SHA-256,
and writes a crawl log. Parsing is done separately (build_corpus) from the snapshots,
so a frozen corpus can be rebuilt exactly without touching the network.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urldefrag, urlparse

import requests
from bs4 import BeautifulSoup

from .parse_html import body_containers

log = logging.getLogger(__name__)


def _norm_url(base: str, href: str) -> str:
    url = urldefrag(urljoin(base, href))[0]
    # category pages redirect "<cat>/index.php" -> "<cat>/"; normalise early
    if url.endswith("/index.php"):
        url = url[: -len("index.php")]
    return url


def _is_pdf(url: str) -> bool:
    return urlparse(url).path.lower().endswith(".pdf")


class Crawler:
    def __init__(self, cfg: dict, raw_dir: Path, log_path: Path):
        c = cfg["crawl"]
        self.c = c
        self.raw_dir = Path(raw_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.session.headers["User-Agent"] = c["user_agent"]
        self.entries: list[dict] = []
        self.exclusions: list[dict] = []
        self._last = 0.0

    # ------------------------------------------------------------------ fetching
    def _fetch(self, url: str) -> requests.Response | None:
        wait = self.c["delay_seconds"] - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.time()
        try:
            r = self.session.get(url, timeout=self.c["timeout_seconds"], allow_redirects=True)
        except requests.RequestException as e:
            self.exclusions.append({"url": url, "reason": f"fetch_error: {e}"})
            log.warning("fetch failed %s: %s", url, e)
            return None
        if r.status_code != 200:
            self.exclusions.append({"url": url, "reason": f"http_{r.status_code}"})
            return None
        return r

    def _snapshot(self, url: str, r: requests.Response, kind: str, **extra) -> dict:
        body = r.content
        sha = hashlib.sha256(body).hexdigest()
        ext = "pdf" if kind == "pdf" else "html"
        path = self.raw_dir / f"{sha}.{ext}"
        if not path.exists():
            path.write_bytes(body)
        entry = {
            "url": url,
            "final_url": r.url,
            "kind": kind,
            "sha256": sha,
            "snapshot": str(path.name),
            "bytes": len(body),
            "content_type": r.headers.get("Content-Type", ""),
            "crawl_ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **extra,
        }
        self.entries.append(entry)
        return entry

    # ------------------------------------------------------------------ allowlist
    def _allowed_page(self, url: str) -> bool:
        if _is_pdf(url):
            return False
        if not any(url.startswith(p) for p in self.c["allow_prefixes"]):
            return False
        # category landing pages are listings, not policies
        return url.rstrip("/") not in {p.rstrip("/") for p in self.c["allow_prefixes"]}

    def _allowed_pdf(self, url: str) -> bool:
        return _is_pdf(url) and urlparse(url).netloc in set(self.c["pdf_allow_hosts"])

    def _pilot_ok(self, url: str) -> bool:
        pil = self.c.get("pilot_only") or []
        return not pil or any(s in url for s in pil)

    # ------------------------------------------------------------------ crawl
    def run(self) -> list[dict]:
        policy_pages: dict[str, str] = {}  # url -> category label
        for seed in self.c["seeds"]:
            r = self._fetch(seed)
            if r is None:
                continue
            soup = BeautifulSoup(r.text, "html.parser")
            label = (soup.find("h1").get_text(" ", strip=True) if soup.find("h1") else "") or seed
            main = soup.find("main") or soup
            for a in main.find_all("a", href=True):
                url = _norm_url(r.url, a["href"])
                if self._allowed_page(url) and url.startswith(seed.rstrip("/") + "/"):
                    policy_pages.setdefault(url, label)
        for url in self.c.get("extra_urls") or []:
            policy_pages.setdefault(url, "Extra")

        log.info("found %d policy pages", len(policy_pages))
        for url, category in sorted(policy_pages.items()):
            if not self._pilot_ok(url):
                continue
            r = self._fetch(url)
            if r is None:
                continue
            self._snapshot(url, r, "html", category=category)
            soup = BeautifulSoup(r.text, "html.parser")
            anchors = [a for c in body_containers(soup) for a in c.find_all("a", href=True)]
            for a in anchors:
                link = _norm_url(r.url, a["href"])
                if self._allowed_pdf(link):
                    pr = self._fetch(link)
                    if pr is not None and pr.content[:4] == b"%PDF":
                        self._snapshot(link, pr, "pdf", category=category, parent_url=url,
                                       link_text=a.get_text(" ", strip=True))
                    elif pr is not None:
                        self.exclusions.append({"url": link, "reason": "not_a_pdf"})
                elif _is_pdf(link):
                    self.exclusions.append({"url": link, "reason": "pdf_host_not_allowlisted", "from": url})
                elif link.startswith("http") and not link.startswith("mailto"):
                    if not self._allowed_page(link) and "wm.edu" in urlparse(link).netloc:
                        self.exclusions.append({"url": link, "reason": "linked_not_allowlisted",
                                                "from": url})
        with open(self.log_path, "w") as f:
            for e in self.entries:
                f.write(json.dumps(e) + "\n")
        excl_path = self.log_path.with_name("crawl_exclusions.jsonl")
        with open(excl_path, "w") as f:
            for e in _dedupe(self.exclusions):
                f.write(json.dumps(e) + "\n")
        return self.entries


def _dedupe(rows: list[dict]) -> list[dict]:
    seen, out = set(), []
    for r in rows:
        k = (r["url"], r["reason"])
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out
