"""Aggregate run outputs into tables, paired differences vs. B3, and a markdown report."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..textutils import read_jsonl
from .grading import suggest_failures
from .metrics import (PostHocJudge, answer_relevancy, decision_table, efficiency,
                      retrieval_metrics)
from .stats import paired_bootstrap, spearman


def load_run(run_dir: Path) -> tuple[str, list[dict]]:
    meta = json.loads((Path(run_dir) / "run_meta.json").read_text())
    return meta["system"], read_jsonl(Path(run_dir) / "outputs.jsonl")


def _fmt(x, nd=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def per_question_table(runs: dict[str, list[dict]], items: dict[str, dict], docs: dict,
                       judge: PostHocJudge | None, embed_model: str | None,
                       grades: list[dict] | None) -> pd.DataFrame:
    gmap: dict[tuple[str, str], list[int]] = defaultdict(list)
    for g in grades or []:
        if g["correctness"] is not None:
            gmap[(g["system"], g["qid"])].append(g["correctness"])
    rows = []
    for sysname, recs in runs.items():
        rel = answer_relevancy(recs, embed_model) if embed_model else [None] * len(recs)
        for rec, ar in zip(recs, rel):
            it = items.get(rec["qid"])
            if it is None:
                continue
            ret = retrieval_metrics(rec, it) if rec.get("retrieved") else None
            sup = judge.score(rec) if judge else None
            corr = None   # human correctness is reported only when grades are supplied
            if grades is not None:
                if it["gold_decision"] == "answer" and rec["decision"] in ("abstain", "clarify", "error"):
                    corr = 0.0                                # mistaken abstention scored 0
                elif gmap.get((sysname, rec["qid"])):
                    corr = float(np.mean(gmap[(sysname, rec["qid"])]))
            row = {"system": sysname, "qid": rec["qid"], "category": it["category"],
                   "family_group": it["family_group"], "gold_decision": it["gold_decision"],
                   "decision": rec["decision"], "correctness": corr, "answer_relevancy": ar,
                   "latency_s": rec.get("timings", {}).get("total_s"),
                   "failures_auto": ",".join(suggest_failures(rec, it, ret, sup, docs))}
            row.update({k: v for k, v in (ret or {}).items()})
            row.update({k: v for k, v in (sup or {}).items()})
            rows.append(row)
    return pd.DataFrame(rows)


def build_report(runs: dict[str, list[dict]], items: dict[str, dict], df: pd.DataFrame,
                 baseline: str, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "per_question.csv", index=False)
    groups = {q: it["family_group"] for q, it in items.items()}
    summary: dict = {"systems": {}, "paired_vs_baseline": {}, "baseline": baseline}
    metric_cols = ["recall@k", "hit@k", "mrr", "span_recall@k", "context_precision", "correctness",
                   "claim_support", "citation_support", "citation_coverage", "unsupported_claims",
                   "answer_relevancy"]

    for s, recs in runs.items():
        sub = df[df.system == s]
        agg = {c: float(sub[c].mean()) for c in metric_cols if c in sub and sub[c].notna().any()}
        agg.update(decision_table([r for r in recs if r["qid"] in items], items))
        agg.update(efficiency(recs))
        agg["by_category"] = {cat: {c: float(g[c].mean()) for c in metric_cols if c in g and g[c].notna().any()}
                              for cat, g in sub.groupby("category")}
        # RAGAs-style diagnostics vs human correctness
        if "correctness" in sub and sub["correctness"].notna().sum() >= 3:
            agg["spearman_vs_human"] = {
                c: spearman(sub[c].tolist(), sub["correctness"].tolist())
                for c in ("claim_support", "answer_relevancy", "recall@k", "context_precision") if c in sub}
        summary["systems"][s] = agg

    if baseline in runs:
        base = df[df.system == baseline].set_index("qid")
        for s in runs:
            if s == baseline:
                continue
            cur = df[df.system == s].set_index("qid")
            summary["paired_vs_baseline"][s] = {}
            for c in ("correctness", "unsupported_claims", "claim_support", "recall@k", "mrr"):
                if c in cur and c in base:
                    a = {q: float(v) for q, v in cur[c].items() if pd.notna(v)}
                    b = {q: float(v) for q, v in base[c].items() if pd.notna(v)}
                    summary["paired_vs_baseline"][s][c] = paired_bootstrap(a, b, groups)
            pv = summary["paired_vs_baseline"][s]
            corr, uns = pv.get("correctness", {}), pv.get("unsupported_claims", {})
            summary["paired_vs_baseline"][s]["success_criterion"] = {
                "higher_correctness": bool(corr.get("ci_low", float("nan")) > 0),
                "fewer_unsupported_claims": bool(uns.get("ci_high", float("nan")) < 0),
                "note": "also compare coverage, false abstentions and latency in the summary table",
            }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    (out_dir / "report.md").write_text(render_markdown(summary))
    return summary


def render_markdown(summary: dict) -> str:
    sysd = summary["systems"]
    cols = [("correctness", "Correct (0-2)"), ("recall@k", "Sec R@5"), ("mrr", "MRR"),
            ("span_recall@k", "Span R@5"), ("claim_support", "Claim sup."), ("citation_support", "Cit. sup."),
            ("citation_coverage", "Cit. cov."), ("unsupported_claims", "Unsup./ans"),
            ("coverage", "Coverage"), ("false_abstentions", "False abst."),
            ("abstain_precision", "Abst. P"), ("abstain_recall", "Abst. R"),
            ("appropriate_clarification_rate", "Clarify ok"),
            ("latency_median_s", "Lat. p50 (s)"), ("latency_p95_s", "Lat. p95 (s)"),
            ("input_tokens_mean", "In tok"), ("output_tokens_mean", "Out tok"), ("cost_usd_total", "Cost $")]
    lines = ["# PolicyQA evaluation report", "", "## Systems", "",
             "| System | " + " | ".join(h for _, h in cols) + " |",
             "|---|" + "---|" * len(cols)]
    for s, a in sysd.items():
        lines.append(f"| {s} | " + " | ".join(_fmt(a.get(c), 2 if c.startswith(("lat", "input", "output")) else 3)
                                              for c, _ in cols) + " |")
    lines += ["", "## By category (correctness / section Recall@5 / claim support)", ""]
    cats = sorted({c for a in sysd.values() for c in a.get("by_category", {})})
    lines.append("| System | " + " | ".join(cats) + " |")
    lines.append("|---|" + "---|" * len(cats))
    for s, a in sysd.items():
        cells = []
        for c in cats:
            m = a.get("by_category", {}).get(c, {})
            cells.append(f"{_fmt(m.get('correctness'), 2)} / {_fmt(m.get('recall@k'), 2)} / {_fmt(m.get('claim_support'), 2)}")
        lines.append(f"| {s} | " + " | ".join(cells) + " |")
    if summary["paired_vs_baseline"]:
        lines += ["", f"## Paired differences vs {summary['baseline']} (cluster bootstrap 95% CI, by family group)", "",
                  "| System | Metric | n | Mean diff | 95% CI | p (sign-flip) |", "|---|---|---|---|---|---|"]
        for s, pv in summary["paired_vs_baseline"].items():
            for m, r in pv.items():
                if m == "success_criterion":
                    continue
                lines.append(f"| {s} | {m} | {r['n']} | {_fmt(r['mean_diff'])} | "
                             f"[{_fmt(r['ci_low'])}, {_fmt(r['ci_high'])}] | {_fmt(r['p_value'])} |")
            sc = pv.get("success_criterion", {})
            lines.append(f"| {s} | **success criterion** | | higher correctness: {sc.get('higher_correctness')} | "
                         f"fewer unsupported: {sc.get('fewer_unsupported_claims')} | |")
    corr = {s: a.get("spearman_vs_human") for s, a in sysd.items() if a.get("spearman_vs_human")}
    if corr:
        lines += ["", "## RAGAs-style diagnostics vs human correctness (Spearman)", ""]
        for s, d in corr.items():
            lines.append(f"- {s}: " + ", ".join(f"{k}={_fmt(v, 2)}" for k, v in d.items()))
    return "\n".join(lines) + "\n"
