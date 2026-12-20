import json

from policyqa.evaluation.llm_judge import judge_run, judge_user, load_llm_grades, needs_judge
from policyqa.generation.llm import LLMResult

ITEMS = {
    "q1": {"id": "q1", "question": "How far ahead?", "gold_decision": "answer", "reference_answer": "Twelve weeks.",
           "evidence_spans": [{"doc_id": "d", "text": "twelve (12) weeks before"}], "notes": ""},
    "q2": {"id": "q2", "question": "Mini fridge?", "gold_decision": "abstain", "reference_answer": "",
           "evidence_spans": [], "notes": "not covered"},
}


class FakeLLM:
    def __init__(self):
        self.calls = []

    def complete(self, system, user, json_mode=True, schema=None, max_tokens=None):
        self.calls.append(user)
        return LLMResult(json.dumps({"rationale": "ok", "score": 2}), 10, 5, 0.0, "fake-judge")


def test_prompt_hides_system_and_shows_reference():
    u = judge_user(ITEMS["q1"], {"qid": "q1", "system": "proposed", "decision": "answer", "answer": "12 weeks [S1]"})
    assert "Twelve weeks." in u and "twelve (12) weeks before" in u and "proposed" not in u
    assert "EXPECTED BEHAVIOUR: ANSWER" in u


def test_mistaken_abstention_not_sent():
    assert not needs_judge(ITEMS["q1"], {"decision": "abstain"})
    assert needs_judge(ITEMS["q2"], {"decision": "abstain"})


def test_judge_run_resumes_and_loads(tmp_path):
    recs = [{"qid": "q1", "decision": "answer", "answer": "12 weeks"},
            {"qid": "q2", "decision": "answer", "answer": "Yes."},
            {"qid": "q1x", "decision": "answer", "answer": "not in benchmark"}]
    (tmp_path / "outputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    llm = FakeLLM()
    assert judge_run(tmp_path, ITEMS, llm, workers=2) == (2, 2)
    assert judge_run(tmp_path, ITEMS, llm, workers=2) == (0, 2)   # resume: nothing new
    assert len(llm.calls) == 2
    grades = load_llm_grades(tmp_path, "proposed")
    assert {(g["system"], g["qid"], g["correctness"]) for g in grades} == {("proposed", "q1", 2), ("proposed", "q2", 2)}
