"""Run a system over benchmark questions (resumable) and record environment + freeze status."""
from __future__ import annotations

import json
import logging
import platform
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from ..config import ROOT, config_hash
from ..generation.prompts import prompt_hashes
from ..pipeline import PolicyQA
from ..textutils import read_jsonl, tokenizer_name

log = logging.getLogger(__name__)
FROZEN = ROOT / "configs" / "frozen.json"
PKGS = ["torch", "sentence-transformers", "transformers", "rank-bm25", "anthropic", "openai",
        "numpy", "pymupdf", "beautifulsoup4", "tiktoken"]


def environment() -> dict:
    env = {"python": sys.version.split()[0], "platform": platform.platform(),
           "processor": platform.processor() or platform.machine(), "tokenizer": tokenizer_name()}
    for p in PKGS:
        try:
            env[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            env[p] = None
    try:
        import torch
        env["cuda"] = torch.cuda.is_available()
        env["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    return env


def freeze_record(cfg: dict) -> dict:
    corpus = ROOT / cfg["paths"]["corpus_file"]
    import hashlib
    return {"config_hash": config_hash(cfg), "prompts": prompt_hashes(),
            "corpus_sha256": hashlib.sha256(corpus.read_bytes()).hexdigest() if corpus.exists() else None,
            "generator": {k: cfg["generation"][k] for k in ("provider", "model", "temperature", "max_tokens")},
            "embedder": cfg["retrieval"]["embedder"]["model"],
            "reranker": cfg["retrieval"]["reranker"]["model"],
            "nli": cfg["support"]["nli_model"],
            "support": {k: cfg["support"].get(k) for k in ("enabled", "method", "minicheck_model",
                                                            "minicheck_threshold", "revise")}}


def check_frozen(name: str, cfg: dict) -> tuple[bool, str]:
    if not FROZEN.exists():
        return False, "configs/frozen.json not found - run scripts/freeze.py first"
    frozen = json.loads(FROZEN.read_text()).get("systems", {})
    if name not in frozen:
        return False, f"system '{name}' not in frozen.json"
    now, then = freeze_record(cfg), frozen[name]
    diffs = [k for k in then if then[k] != now.get(k)]
    return (not diffs), ("ok" if not diffs else f"changed since freeze: {diffs}")


def run_system(cfg: dict, questions: list[dict], out_dir: Path, split: str,
               allow_unfrozen: bool = False, limit: int | None = None) -> Path:
    name = cfg["system"]["name"]
    if split == "test":
        ok, msg = check_frozen(name, cfg)
        if not ok and not allow_unfrozen:
            raise SystemExit(f"Refusing to run held-out test split: {msg}. Use --allow-unfrozen to override.")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "outputs.jsonl"
    done = {r["qid"] for r in read_jsonl(out_file)} if out_file.exists() else set()
    meta = {"system": name, "split": split, "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "freeze": freeze_record(cfg), "frozen_check": check_frozen(name, cfg)[1],
            "environment": environment(), "config": cfg}
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    qa = PolicyQA(cfg)
    todo = [q for q in questions if q["id"] not in done][: limit or None]
    with open(out_file, "a", encoding="utf-8") as f:
        for i, item in enumerate(todo, 1):
            try:
                resp = qa.answer(item["question"])
                rec = resp.to_record()
            except Exception as e:  # keep going; record the failure
                log.exception("failed on %s", item["id"])
                rec = {"question": item["question"], "system": name, "decision": "error", "answer": "",
                       "claims": [], "retrieved": [], "flags": [f"error:{type(e).__name__}:{e}"],
                       "timings": {}, "usage": {}}
            rec["qid"] = item["id"]
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                log.info("%s: %d/%d", name, i, len(todo))
    return out_file
