#!/usr/bin/env python
"""Compare candidate claim-support checkers against reference labels (development set only).

This is how the support checker of the Proposed system was chosen (report, Sec. 5.4):
MiniCheck-RoBERTa-Large on whole cited passages with their heading kept 85% of supported
claims vs. 73% for windowed NLI, while catching as many unsupported ones.

    python scripts/compare_checkers.py collect                       # claims from dev runs
    python scripts/compare_checkers.py label --base-url http://127.0.0.1:8200/v1 \
        --model google/gemma-4-31B-it-qat-w4a16-ct                   # reference labels (judge model)
    python scripts/compare_checkers.py score                         # P(supported) per checker (GPU)
    python scripts/compare_checkers.py report                        # accept rate / recall / catches

Claims come from the generator's raw output (before any support filtering) of the dev runs of
B3 and the initial Proposed system with Qwen3-8B and Qwen3-4B: only answers the generator
marked "answer", and only claims citing a retrieved passage. The original analysis used 484 such
claims; collecting again from the final run files gives slightly more (498), because two dev runs
were later de-duplicated (scripts/dedupe_outputs.py).
"""
import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

RUNS = ["B3_dense_rag_dev_qwen3-8b", "proposed_dev_qwen3-8b", "B3_dense_rag_dev_qwen3-4b", "proposed_dev_qwen3-4b"]

LABEL_SYSTEM = """You check whether a claim is supported by policy excerpts.
SUPPORTED: everything the claim asserts is stated in, or directly follows from, the excerpts.
Paraphrase is fine. Naming the topic of the excerpt (its policy title or section heading, given
above each excerpt) is fine. Minor wording differences that do not change meaning are fine.
NOT_SUPPORTED: the claim adds a fact, number, condition, scope or conclusion that the excerpts do
not state, or overgeneralises (e.g. drops a stated exception), or the excerpts are about something else.
Reply with JSON: {"rationale": "<one sentence>", "label": "supported" | "not_supported"}"""
LABEL_SCHEMA = {"type": "object", "properties": {"rationale": {"type": "string"},
                "label": {"type": "string", "enum": ["supported", "not_supported"]}},
                "required": ["rationale", "label"], "additionalProperties": False}


def collect(args):
    claims = []
    for run in args.runs:
        for line in (ROOT / "runs" / run / "outputs.jsonl").read_text().splitlines():
            r = json.loads(line)
            by_sid = {p["source_id"]: p for p in r.get("retrieved", [])}
            try:
                gen = json.loads(r.get("raw_generation") or "")
            except json.JSONDecodeError:
                continue
            if not isinstance(gen, dict) or gen.get("decision") != "answer":
                continue
            for c in gen.get("claims") or []:
                cited = [by_sid[s] for s in c.get("citations", []) if s in by_sid]
                if not c.get("text") or not cited:
                    continue
                cid = hashlib.sha1(f"{run}|{r['qid']}|{c['text']}".encode()).hexdigest()[:10]
                claims.append({"cid": cid, "run": run, "qid": r["qid"], "question": r["question"],
                               "claim": c["text"],
                               "cited": [{k: p[k] for k in ("source_id", "doc_id", "header", "section_ids", "text")}
                                         for p in cited]})
    json.dump(claims, open(args.dir / "claims.json", "w"))
    print(len(claims), "claims ->", args.dir / "claims.json")


def heading(p):
    return f"{p['header']} > {(p['section_ids'] or [''])[0].split('::')[-1]}"


def label(args):
    from policyqa.generation.llm import LLM, parse_json
    llm = LLM({"provider": "openai", "model": args.model, "base_url": args.base_url, "temperature": 0.0,
               "max_tokens": 200, "timeout_seconds": 300, "structured_output": True, "enable_thinking": False})
    claims = json.load(open(args.dir / "claims.json"))

    def one(c):
        ex = "\n\n".join(f"[{p['source_id']}] {heading(p)}\n{p['text']}" for p in c["cited"])
        r = llm.complete(LABEL_SYSTEM, f"EXCERPTS:\n{ex}\n\nCLAIM: {c['claim']}", json_mode=True,
                         schema=LABEL_SCHEMA, max_tokens=200)
        d = parse_json(r.text) or {}
        return {"cid": c["cid"], "label": d.get("label"), "rationale": d.get("rationale", "")}

    with ThreadPoolExecutor(args.workers) as ex:
        labels = list(ex.map(one, claims))
    json.dump(labels, open(args.dir / "labels.json", "w"))
    print(sum(x["label"] == "supported" for x in labels), "supported of", len(labels),
          "| unparsed", sum(x["label"] is None for x in labels))


def score(args):
    import numpy as np
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from policyqa.support.verify import candidate_premises

    claims = json.load(open(args.dir / "claims.json"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    class Pair:
        def __init__(self, name, pos):
            self.tok = AutoTokenizer.from_pretrained(name)
            self.m = AutoModelForSequenceClassification.from_pretrained(name).eval().to(dev)
            lab = {v.lower(): int(k) for k, v in self.m.config.id2label.items()}
            self.pos = lab.get(pos, 1) if isinstance(pos, str) else pos

        @torch.no_grad()
        def __call__(self, pairs, bs=16):
            out = []
            for i in range(0, len(pairs), bs):
                enc = self.tok([a for a, _ in pairs[i:i + bs]], [b for _, b in pairs[i:i + bs]],
                               truncation="only_first", max_length=512, padding=True, return_tensors="pt").to(dev)
                out.extend(torch.softmax(self.m(**enc).logits, -1)[:, self.pos].tolist())
            return out

    def chunks(text, words=350):
        w = text.split()
        return [" ".join(w[i:i + words]) for i in range(0, max(1, len(w)), 300)] or [text]

    def run(model, premises, name):
        pairs, owner = [], []
        for k, c in enumerate(claims):
            for p in premises(c):
                pairs.append((p, c["claim"]))
                owner.append(k)
        best = np.zeros(len(claims))
        for k, v in zip(owner, model(pairs)):
            best[k] = max(best[k], v)
        print(name, "pairs", len(pairs), flush=True)
        return best.tolist()

    def windows(c):
        return candidate_premises(c["claim"], [p["text"] for p in c["cited"]], 8)

    def windows_head(c):
        return [heading(p) + ": " + w for p in c["cited"] for w in candidate_premises(c["claim"], [p["text"]], 8)]

    def full_head(c):
        joined = [" ".join(heading(p) + ": " + p["text"] for p in c["cited"])] if len(c["cited"]) > 1 else []
        return [heading(p) + ": " + ch for p in c["cited"] for ch in chunks(p["text"])] + joined

    res = {}
    m = Pair("cross-encoder/nli-deberta-v3-base", "entailment")
    res["nli_base_windows"] = run(m, windows, "nli_base_windows")
    res["nli_base_windows+heading"] = run(m, windows_head, "nli_base_windows+heading")
    m = Pair("MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli", "entailment")
    res["nli_large_windows+heading"] = run(m, windows_head, "nli_large_windows+heading")
    res["nli_large_fullpassage+heading"] = run(m, full_head, "nli_large_fullpassage+heading")
    m = Pair("lytang/MiniCheck-RoBERTa-Large", 1)
    res["minicheck_roberta_full+heading"] = run(m, full_head, "minicheck_roberta_full+heading")
    m = Pair("lytang/MiniCheck-DeBERTa-v3-Large", 1)
    res["minicheck_deberta_full+heading"] = run(m, full_head, "minicheck_deberta_full+heading")
    res["minicheck_deberta_windows+heading"] = run(m, windows_head, "minicheck_deberta_windows+heading")
    json.dump({"cids": [c["cid"] for c in claims], "scores": res}, open(args.dir / "checker_scores.json", "w"))


def report(args):
    import numpy as np
    s_all = json.load(open(args.dir / "checker_scores.json"))
    lab = {x["cid"]: x["label"] == "supported" for x in json.load(open(args.dir / "labels.json"))}
    y = np.array([lab[c] for c in s_all["cids"]])
    print(f"n={len(y)}, reference-supported={y.mean():.2f}\n")
    print("| checker | thr | accept rate | keeps supported | precision | catches unsupported | balanced acc |")
    print("|---|---|---|---|---|---|---|")
    for name, s in s_all["scores"].items():
        s = np.array(s)
        for thr in (0.5, 0.3, 0.1):
            p = s >= thr
            rec = (p & y).sum() / y.sum()
            prec = (p & y).sum() / max(p.sum(), 1)
            spec = (~p & ~y).sum() / (~y).sum()
            print(f"| {name} | {thr} | {p.mean():.2f} | {rec:.2f} | {prec:.2f} | {spec:.2f} | {(rec + spec) / 2:.2f} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["collect", "label", "score", "report"])
    ap.add_argument("--dir", type=Path, default=ROOT / "reports" / "checker_comparison")
    ap.add_argument("--runs", nargs="+", default=RUNS)
    ap.add_argument("--base-url", default="http://127.0.0.1:8200/v1")
    ap.add_argument("--model", default="google/gemma-4-31B-it-qat-w4a16-ct")
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()
    args.dir.mkdir(parents=True, exist_ok=True)
    {"collect": collect, "label": label, "score": score, "report": report}[args.step](args)


if __name__ == "__main__":
    main()
