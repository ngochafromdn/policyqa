from policyqa.retrieval.applicability import Applicability, check_conflicts, question_audience
from policyqa.schema import Chunk, Document, Passage


def _doc(doc_id, title, audience=None, family=""):
    return Document(doc_id, "https://www.wm.edu/x", title, "html", audience=audience or [],
                    audience_verified=bool(audience), family=family)


DOCS = {d.doc_id: d for d in [
    _doc("aup-fs", "Acceptable Use Policy for Faculty & Staff", ["faculty_staff"], "acceptable-use"),
    _doc("aup-st", "Acceptable Use Policy for Students", ["students"], "acceptable-use"),
    _doc("travel", "International Travel Policy"),
]}


def _passages(*doc_ids):
    return [Passage(Chunk(f"{d}#c1", d, "text", d, [], 5), 1.0 - i / 10, i + 1, source_id=f"S{i + 1}")
            for i, d in enumerate(doc_ids)]


def test_clarify_only_when_variant_policy_is_top_ranked():
    app = Applicability()
    check_conflicts(_passages("travel", "aup-st"), DOCS, app)
    assert not app.clarify                        # variant only at rank 2: no clarification
    app = Applicability()
    check_conflicts(_passages("aup-st", "travel"), DOCS, app)
    assert app.clarify and "clarify_audience" in app.flags
    app = Applicability()
    check_conflicts(_passages("travel", "aup-st"), DOCS, app, top_n=2)
    assert app.clarify


def test_stated_audience_suppresses_clarification():
    app = Applicability(audience={"faculty_staff"})
    check_conflicts(_passages("aup-st"), DOCS, app)
    assert not app.clarify


def test_audience_cues():
    assert question_audience("I'm on staff. Can I send campaign emails?") == {"faculty_staff"}
    assert question_audience("How long before a faculty or staff computer goes to sleep?") == {"faculty_staff"}
    assert question_audience("What happens to a student who violates the rules?") == {"students"}
    assert question_audience("Can faculty share student records?") == {"faculty_staff"}
    assert question_audience("Can I park here overnight?") == set()


def test_minicheck_premises_keep_heading_and_join_sources():
    from policyqa.support.verify import minicheck_premises
    ps = _passages("aup-st", "travel")
    prem = minicheck_premises(ps)
    assert prem[0].startswith("aup-st: ") and len(prem) == 3 and "travel: text" in prem[-1]
