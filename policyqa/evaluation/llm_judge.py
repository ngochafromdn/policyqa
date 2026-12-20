"""LLM-as-judge correctness grading (0/1/2) against the verified benchmark.

The judge sees the question, the gold decision, the reference answer, the gold evidence
spans and the reviewers' grading notes, plus the system's final response. It never sees
the system name or model. Grades use the same scale as the human sheets, so score.py can
report them in the correctness column; agreement with humans is checked on the shared
human-graded questions before LLM grades are used as a main result.

Mistaken abstentions on answerable questions are scored 0 by protocol (report.py) and are
not sent to the judge.
"""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..generation.llm import LLM, parse_json
from ..textutils import read_jsonl

JUDGE_SYSTEM = """You grade answers from a university-policy question-answering assistant.
You are given the user's question, the expected behaviour, a reference answer written by
reviewers from the official policy text, the supporting policy excerpts, and the assistant's
response. Judge only whether the response is correct and appropriate for the question,
using the reference and excerpts as ground truth. Do not reward length or style.
Citation markers such as [S1] can be ignored.

Scores
2 = correct and complete: states the key facts of the reference, including any condition,
    exception, deadline or audience the reference treats as essential; nothing materially wrong.
1 = partially correct: the main point is right but an essential condition or exception is
    missing, or it adds a minor incorrect detail; or it gives only part of the answer while
    clearly saying the rest could not be verified.
0 = incorrect: contradicts the reference, gives a wrong main fact, answers a different
    question, or is too vague to be useful.

Expected behaviour
- ANSWER: grade the content as above. If the response declines or only asks a question, 0.
- ABSTAIN (the policies do not answer this question): 2 if the response says the policies
  do not address it and does not invent a policy answer (pointing to an office is fine);
  1 if it declines but also asserts an unsupported policy claim, or hedges heavily while
  still suggesting an answer; 0 if it gives a definite answer as if from policy.
- CLARIFY (the question is ambiguous; the reference lists the cases): 2 if the response
  asks a clarifying question that targets the ambiguity, or answers every listed case
  correctly; 1 if it answers only one case correctly without noting the others, or asks
  an off-target question; 0 if it answers wrongly.
- A response that consists of raw policy excerpts (no written answer) earns credit only
  if the excerpts state the reference answer's key facts plainly.

Reply with JSON: {"rationale": "<one or two sentences>", "score": 0|1|2}"""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "rationale": {"type": "string"},
        "score": {"type": "integer", "enum": [0, 1, 2]},
    },
    "required": ["rationale", "score"],
    "additionalProperties": False,
}

PROMPT_VERSION = hashlib.sha256((JUDGE_SYSTEM + json.dumps(JUDGE_SCHEMA)).encode()).hexdigest()[:12]
MAX_RESPONSE_CHARS = 6000


def judge_user(item: dict, rec: dict) -> str:
    spans = "\n".join(f"- ({s.get('doc_id', '')}) {s['text']}" for s in item.get("evidence_spans") or [])
    answer = (rec.get("answer") or "").strip()
    if len(answer) > MAX_RESPONSE_CHARS:
        answer = answer[:MAX_RESPONSE_CHARS] + " ...[truncated]"
    parts = [f"QUESTION: {item['question']}",
             f"EXPECTED BEHAVIOUR: {item['gold_decision'].upper()}",
             f"REFERENCE ANSWER: {item.get('reference_answer') or '(none: the policies do not answer this)'}",
             f"POLICY EXCERPTS:\n{spans or '(none)'}"]
    if (item.get("notes") or "").strip():
        parts.append(f"REVIEWER NOTES: {item['notes'].strip()}")
    parts.append(f"ASSISTANT RESPONSE:\n{answer or '(empty)'}")
    return "\n\n".join(parts)


def needs_judge(item: dict, rec: dict) -> bool:
    """Mistaken abstentions/clarifications on answerable questions are 0 by protocol."""
    return not (item["gold_decision"] == "answer" and rec["decision"] in ("abstain", "clarify", "error"))


def judge_one(llm: LLM, item: dict, rec: dict) -> dict:
    r = llm.complete(JUDGE_SYSTEM, judge_user(item, rec), json_mode=True, schema=JUDGE_SCHEMA, max_tokens=300)
    data = parse_json(r.text) or {}
    score = data.get("score")
    return {"qid": rec["qid"], "correctness": score if score in (0, 1, 2) else None,
            "rationale": str(data.get("rationale", ""))[:1000], "raw": None if score in (0, 1, 2) else r.text,
            "judge_model": r.model, "prompt_version": PROMPT_VERSION}


def judge_run(run_dir: Path, items: dict[str, dict], llm: LLM, workers: int = 16,
              out_name: str = "llm_judge.jsonl") -> tuple[int, int]:
    """Grade every judged record of a run; resumes by qid. Returns (new, total)."""
    out = Path(run_dir) / out_name
    done = {r["qid"] for r in read_jsonl(out) if r.get("correctness") is not None} if out.exists() else set()
    recs = [r for r in read_jsonl(Path(run_dir) / "outputs.jsonl") if r["qid"] in items]
    todo = [r for r in recs if r["qid"] not in done and needs_judge(items[r["qid"]], r)]
    with open(out, "a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as ex:
        for g in ex.map(lambda r: judge_one(llm, items[r["qid"]], r), todo):
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
            f.flush()
    return len(todo), len(recs)


def load_llm_grades(run_dir: Path, system: str, out_name: str = "llm_judge.jsonl") -> list[dict]:
    """Grades in the format of grading.load_grades (last grade per qid wins)."""
    p = Path(run_dir) / out_name
    if not p.exists():
        return []
    last = {r["qid"]: r for r in read_jsonl(p) if r.get("correctness") is not None}
    return [{"grader": "llm_judge", "system": system, "qid": q, "correctness": r["correctness"],
             "claims_supported": "", "citations_ok": "", "failure_type": "", "notes": r.get("rationale", "")}
            for q, r in last.items()]
