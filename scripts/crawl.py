#!/usr/bin/env python
"""Crawl allowlisted Policy Library pages + linked official PDFs into snapshots.

    python scripts/crawl.py                       # all three categories
    python scripts/crawl.py --pilot acceptable-use honor-code smoking
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from policyqa.config import load_config, resolve  # noqa: E402
from policyqa.ingest.crawl import Crawler  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--pilot", nargs="*", default=None, help="URL substrings to restrict the crawl to")
    ap.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. crawl.delay_seconds=2")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config, args.set)
    if args.pilot is not None:
        cfg["crawl"]["pilot_only"] = args.pilot
    raw = resolve(cfg, cfg["paths"]["raw_dir"])
    log_path = resolve(cfg, cfg["paths"]["corpus_file"]).parent / "crawl_log.jsonl"
    entries = Crawler(cfg, raw, log_path).run()
    print(f"saved {len(entries)} snapshots -> {raw}\ncrawl log -> {log_path}")


if __name__ == "__main__":
    main()
