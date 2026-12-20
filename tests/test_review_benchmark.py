"""Tests for scripts/review_benchmark.py (benchmark human-review tool)."""
import importlib.util
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("review_benchmark", ROOT / "scripts" / "review_benchmark.py")
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)


@pytest.fixture(scope="module")
def corpus():
    return rb.Corpus(ROOT / rb.CORPUS)


@pytest.fixture(scope="module")
def pool():
    return rb.load_pool(ROOT / rb.DRAFTS, ROOT / rb.RESERVE)


def editable(it):
    return {k: it.get(k) for k in rb.EDITABLE}


def test_plan_keeps_families_together_and_balances_reviewers(pool):
    plan = rb.make_plan(pool, ["HH", "FL", "HN"], seed=13)["items"]
    assert set(plan) == set(pool)
    fam_split = {}
    for iid, v in plan.items():
        g = pool[iid]["family_group"]
        assert fam_split.setdefault(g, v["split"]) == v["split"], f"family {g} spans splits"
    drafts = [i for i, v in plan.items() if v["pool"] == "draft"]
    dev = sum(plan[i]["split"] == "dev" for i in drafts)
    assert abs(dev - len(drafts) / 3) <= 10
    per = Counter(plan[i]["assignee"] for i in drafts)
    assert set(per) == {"HH", "FL", "HN"} and max(per.values()) - min(per.values()) <= 3
    assert all(plan[i]["assignee"] is None for i, v in plan.items() if v["pool"] == "reserve")
    # deterministic: the split must not change between runs
    assert rb.make_plan(pool, ["HH", "FL", "HN"], seed=13)["items"] == plan


def test_drafts_pass_automatic_span_and_section_checks(corpus, pool):
    errors = {i: [f for f in rb.item_flags(it, corpus, pool) if f["level"] == "error"]
              for i, it in pool.items()}
    assert not {i: e for i, e in errors.items() if e}


def test_flags_catch_missing_span_and_bad_section(corpus, pool):
    it = dict(pool["d0001"])
    it["evidence_spans"] = [{"doc_id": "academic-credit-hour", "text": "this sentence is not in the policy"}]
    it["gold_sections"] = ["academic-credit-hour::No Such Section"]
    msgs = [f["msg"] for f in rb.item_flags(it, corpus, pool) if f["level"] == "error"]
    assert any("not found verbatim" in m for m in msgs)
    assert any("Gold section not in the frozen corpus" in m for m in msgs)


def test_flags_family_moved_across_splits(corpus, pool):
    p = {i: dict(v) for i, v in pool.items()}
    plan = rb.make_plan(p, ["HH", "FL", "HN"], seed=13)["items"]
    for i in p:
        p[i]["_split"] = plan[i]["split"]
    a = next(i for i in p if plan[i]["split"] == "dev" and p[i]["_pool"] == "draft")
    b = next(i for i in p if plan[i]["split"] == "test" and p[i]["_pool"] == "draft")
    it = {**p[a], "family_group": p[b]["family_group"]}
    assert any("leak" in f["msg"] for f in rb.item_flags(it, corpus, p) if f["level"] == "error")


def test_search_ranks_rare_terms_and_exact_phrases(corpus):
    hits = corpus.search('"shall not be shared"')
    assert [h["doc_id"] for h in hits] == ["acceptable-use-faculty-staff"]
    assert corpus.search("the and of") == []
    top = corpus.search("smoking within feet of entries and exits")[0]
    assert top["doc_id"] == "smoking"


def test_status_rules():
    acc = {"decision": "accept", "item": {"question": "q"}}
    rej = {"decision": "reject", "item": {"question": "q"}}
    team = {"decision": "team", "item": {"question": "q"}}
    assert rb.item_status({}) == "todo"
    assert rb.item_status({"HH": acc}) == "accepted"
    assert rb.item_status({"HH": acc, "FL": acc}) == "accepted"
    assert rb.item_status({"HH": acc, "FL": {"decision": "accept", "item": {"question": "other"}}}) == "conflict"
    assert rb.item_status({"HH": acc, "FL": rej}) == "conflict"
    assert rb.item_status({"HH": rej}) == "rejected"
    assert rb.item_status({"HH": acc, "FL": team}) == "team"


def test_review_then_build_round_trip(tmp_path, pool, capsys):
    review = tmp_path / "review"
    args = SimpleNamespace(drafts=rb.DRAFTS, reserve=rb.RESERVE, corpus=rb.CORPUS, review_dir=str(review),
                           reviewers=None, seed=13, force=False, reviewer="HH", out=str(tmp_path / "bench.jsonl"),
                           include_reserve=False, use=None)
    rb.cmd_plan(args)
    with pytest.raises(SystemExit):           # the split is made once
        rb.cmd_plan(args)
    app = rb.App(args)
    with pytest.raises(ValueError):
        app.record({"id": "d0001", "decision": "reject", "item": editable(pool["d0001"])})  # no reason
    bad = editable(pool["d0001"]) | {"gold_sections": []}
    with pytest.raises(ValueError):
        app.record({"id": "d0001", "decision": "accept", "item": bad})                   # errors block accept
    edited = editable(pool["d0001"]) | {"reference_answer": "Edited answer."}
    assert app.record({"id": "d0001", "decision": "accept", "item": edited})["edited"]
    app.record({"id": "d0002", "decision": "reject", "reason": "dup", "item": editable(pool["d0002"])})
    app.record({"id": "d0002", "decision": "accept", "item": editable(pool["d0002"])})    # latest wins
    rb.cmd_build(args)
    out = [json.loads(line) for line in open(args.out)]
    assert [i["id"] for i in out] == ["d0001", "d0002"]
    assert out[0]["reference_answer"] == "Edited answer." and out[0]["verified_by"] == ["HH"]
    assert out[0]["edited_by_reviewer"] and not out[1]["edited_by_reviewer"]
    assert all(i["split"] in ("dev", "test") for i in out)
    assert rb.STANDARD_NOTE not in out[0]["notes"]
    assert "validate: OK" in capsys.readouterr().out


def test_human_decision_overrides_auto():
    auto_acc = {"decision": "accept", "item": {"question": "q"}}
    hum_rej = {"decision": "reject", "item": {"question": "q"}}
    hum_edit = {"decision": "accept", "item": {"question": "q2"}}
    assert rb.item_status({"AUTO": auto_acc}) == "accepted"
    assert rb.item_status({"AUTO": auto_acc, "HH": hum_rej}) == "rejected"
    assert rb.item_status({"AUTO": auto_acc, "HH": hum_edit}) == "accepted"     # not a conflict


def test_build_labels_auto_and_human_verification(tmp_path, pool, capsys):
    review = tmp_path / "review"
    args = SimpleNamespace(drafts=rb.DRAFTS, reserve=rb.RESERVE, corpus=rb.CORPUS, review_dir=str(review),
                           reviewers=None, seed=13, force=False, reviewer="AUTO", out=str(tmp_path / "b.jsonl"),
                           include_reserve=False, use=None)
    rb.cmd_plan(args)
    auto = rb.App(args)
    for iid in ("d0001", "d0002", "d0003"):
        auto.record({"id": iid, "decision": "accept", "reason": "checked", "item": editable(pool[iid])})
    human = rb.App(SimpleNamespace(**{**vars(args), "reviewer": "HH"}))
    human.record({"id": "d0002", "decision": "accept", "item": editable(pool["d0002"])})
    human.record({"id": "d0003", "decision": "reject", "reason": "wrong", "item": editable(pool["d0003"])})
    rb.cmd_build(args)
    out = {i["id"]: i for i in map(json.loads, open(args.out))}
    assert set(out) == {"d0001", "d0002"}
    assert out["d0001"]["verified_by"] == ["AUTO"] and out["d0001"]["verification"] == "auto"
    assert out["d0002"]["verified_by"] == ["AUTO", "HH"] and out["d0002"]["verification"] == "auto+human"


def test_spotcheck_sample_and_agreement(tmp_path, pool, capsys):
    review = tmp_path / "review"
    args = SimpleNamespace(drafts=rb.DRAFTS, reserve=rb.RESERVE, corpus=rb.CORPUS, review_dir=str(review),
                           reviewers=None, seed=13, force=False, reviewer="AUTO", out=str(tmp_path / "b.jsonl"), n=6,
                           include_reserve=False, use=None)
    rb.cmd_plan(args)
    auto = rb.App(args)
    ids = sorted(pool)[:12]
    for iid in ids:
        auto.record({"id": iid, "decision": "accept", "reason": "checked", "item": editable(pool[iid])})
    rb.cmd_sample(args)
    spot = json.loads((review / "spotcheck.json").read_text())["items"]
    assert 5 <= len(spot) <= 8 and set(spot) <= set(ids) and set(spot.values()) <= {"HH", "FL", "HN"}
    with pytest.raises(SystemExit):
        rb.cmd_sample(args)                       # drawn once
    first, second = sorted(spot)[:2]
    h = rb.App(SimpleNamespace(**{**vars(args), "reviewer": "HH"}))
    assert h.state()["items"] and any(i["_spot"] for i in h.state()["items"])
    h.record({"id": first, "decision": "accept", "item": editable(pool[first])})
    h.record({"id": second, "decision": "reject", "reason": "wrong", "item": editable(pool[second])})
    rb.spotcheck_report(review)
    out = capsys.readouterr().out
    assert "agreement 1/2 = 50%" in out


def test_plan_add_keeps_existing_split(tmp_path, pool, monkeypatch):
    review = tmp_path / "review"
    extra = tmp_path / "extra.jsonl"
    args = SimpleNamespace(drafts=rb.DRAFTS, reserve=rb.RESERVE, corpus=rb.CORPUS, review_dir=str(review),
                           reviewers=None, seed=13, force=False)
    monkeypatch.setattr(rb, "EXTRA_DRAFTS", [])
    rb.cmd_plan(args)
    before = json.loads((review / "plan.json").read_text())["items"]
    base = pool["d0001"]
    new = [{**base, "id": "a0001", "family_group": base["family_group"]},          # inherits d0001's split
           *({**base, "id": f"a00{k:02d}", "family_group": f"amb-new-{k}", "category": "ambiguous",
              "gold_decision": "clarify"} for k in range(2, 8))]
    rb.write_jsonl(extra, new)
    monkeypatch.setattr(rb, "EXTRA_DRAFTS", [str(extra)])
    rb.cmd_plan_add(args)
    after = json.loads((review / "plan.json").read_text())["items"]
    assert all(after[i] == v for i, v in before.items())
    assert after["a0001"]["split"] == before["d0001"]["split"]
    assert {after[f"a00{k:02d}"]["split"] for k in range(2, 8)} == {"dev", "test"}
