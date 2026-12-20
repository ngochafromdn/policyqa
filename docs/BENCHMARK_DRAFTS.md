# Model-drafted benchmark candidates and their verification

`data/benchmark/drafts_claude.jsonl` holds **300 candidate questions** drafted by Claude on
2026-12-19 from the frozen corpus. They match the proposal's category targets:

| Category | Items | Gold decision |
|---|---|---|
| direct | 120 | answer |
| multi_exception | 60 | answer |
| audience_date | 45 | answer |
| unanswerable | 45 | abstain |
| ambiguous | 30 | clarify |

`data/benchmark/drafts_claude_reserve.jsonl` holds 53 extra items (mostly `direct`) that can
replace drafts the team rejects.

The draft files themselves stay unverified (`verified_by: []`). Decisions are stored separately
in `data/benchmark/review/`, and `benchmark.jsonl` is built from the accepted items only. The
team chose an AI verification pass plus a human spot-check instead of a full human review; see
[AI verification pass and human spot-check](#ai-verification-pass-and-human-spot-check).

## What was checked automatically

- Every `evidence_spans` text appears verbatim (after the repo's `norm_for_match`
  normalization) inside one of the item's `gold_sections` in `data/corpus/documents.jsonl`.
- Every `gold_sections` key exists (`benchmark_tools.py validate` reports only
  "not human-verified").
- No duplicate questions. 39 of the 48 documents are covered; the 9 pointer-only pages
  appear only in `unanswerable` items.

## Review tool

`scripts/review_benchmark.py` shows each draft beside the frozen source text, highlights the
evidence span, searches the whole corpus, and records decisions. It needs only the Python
standard library (no GPU stack, no API key).

```bash
python3 scripts/review_benchmark.py serve --reviewer HH   # your initials; opens http://127.0.0.1:8765
# on the lab VM: add --no-browser, then on your laptop: ssh -L 8765:localhost:8765 <user>@<vm>
python3 scripts/review_benchmark.py status                # progress per person, accepted vs. targets
python3 scripts/review_benchmark.py build                 # accepted items -> data/benchmark/benchmark.jsonl
```

- **Split and assignment are fixed in `data/benchmark/review/plan.json`** (created once with
  `plan`, seed 13). Whole `family_group`s are kept in one split, stratified by category, 1:2
  dev/test: 100 dev and 200 test drafts. Each person has about 100 drafts (33–34 dev,
  66–68 test), with the same mix of categories. Reserve items have a split but no owner.
- **Review your dev items first** (the queue lists them first), so development runs can start
  before the test set is finished. `build` keeps the split from the plan; do **not** run
  `benchmark_tools.py split` afterwards (it now refuses when splits exist).
- Decisions are written to `data/benchmark/review/<INITIALS>.jsonl` (append-only; your latest
  decision on an item wins). Commit only your own file, so there are no merge conflicts.
- **Accept** is enabled only after you tick the category's checklist and the automatic checks show
  no errors (missing gold section, span not found verbatim, family moved across splits…).
  **Reject** and **Needs team** require a reason. You can edit any field before deciding;
  select text in the source panel to add it as an evidence span, or use “+ gold” on a section.
- If a draft is rejected, verify a reserve item of the same category and split to replace it.
- An item enters `benchmark.jsonl` only if every reviewer who decided it accepted the same
  version. Disagreements show as `conflict` and items flagged for the team as `team`
  (`status` lists both).
- The automatic checks help you look; they do not replace reading the source. Paraphrase
  warnings (`d0011`/`d0081`, `d0042`/`d0076`) need a decision: same family, or drop one.

## AI verification pass and human spot-check

The team chose to have the drafts verified by an AI pass instead of three human reviewers,
and to disclose this in the report. The protocol:

1. **AI pass.** Fresh Claude Opus 5.5 agents, which never saw how the items were drafted,
   each checked one batch against the frozen corpus (five batches for the first round, a sixth
   for the second-round `ambiguous` drafts) with the command-line tools
   (`show`, `doc`, `search`, `decide`). Four batches were grouped by document; the fifth held
   all `unanswerable` and `ambiguous` items, because those need whole-corpus searching. Each
   decision is recorded as reviewer `AI` in `data/benchmark/review/AI-b<N>.jsonl`, with a reason
   saying what was checked or changed. Decisions passed the same automatic checks as human ones.
2. **Human spot-check.** `python3 scripts/review_benchmark.py sample --n 30` draws a stratified
   random sample of AI decisions (once, seed 13) and assigns it to HH/FL/HN. In `serve`, choose
   *My spot-check items*: the AI's version is pre-filled, and you accept, edit or reject it as
   usual. `status` reports the human–AI agreement rate. Report that rate in the paper.
3. **Precedence.** A human decision on an item always overrides the AI decision. In
   `benchmark.jsonl`, `verification` is `ai (claude-opus-5-5)`, `human` or `ai+human`, and
   `verified_by` contains `AI` for the AI pass.

Suggested wording for the report: *"Candidate questions were drafted by Claude and verified
against the frozen corpus by an independent AI pass (Claude Opus 5.5, separate context). Three
authors checked a stratified random sample of N items; agreement with the AI decisions was X%."*

## Results of the AI pass (2026-12-19)

| | Items |
|---|---|
| Drafts reviewed (300 first-round + 14 extra `ambiguous`, `drafts_claude_ambiguous.jsonl`) | 314 |
| Accepted unchanged | 195 |
| Accepted after edits (answer, sections, spans, category or audience) | 105 (35% of accepted) |
| Rejected (not really ambiguous, duplicate, gold answer not defensible) | 14 |
| Reserve items reviewed (all accepted, 8 edited; **not used** in the benchmark) | 53 |

- **`benchmark.jsonl`: 300 items, 99 dev / 201 test.** Per category (dev/test): direct 42/90,
  multi_exception 19/37, audience_date 14/28, unanswerable 14/28, ambiguous 10/18. Totals differ
  from the proposal's targets (120/60/45/45/30) mainly because 17 items changed category, most
  of them from multi_exception or audience_date to direct, after the AI pass found a single lookup.
- A second drafting round added 14 `ambiguous` candidates, because only 19 first-round ones
  survived; 9 passed. `plan-add` gave them a split without changing any existing assignment.
- **d0148** (data-classification, laptop storage) was a team decision: kept, because the policy is
  internally inconsistent. Its notes give the grading rule: both sides are needed for a score of 2.
- Corpus issues found during the pass, worth a footnote in the report:
  - some policies contradict themselves: data-classification text vs its storage table;
    general-parking item 21 vs off-street-traffic-parking III on vehicles on walkways;
  - student-organization-recognition's metadata date (Feb 28, 2026) conflicts with its text
    (approved Apr 17, 2026);
  - some appendices and footnotes were parsed into "Related Policies" sections (signage-plaque,
    student-ada, student-disability). This makes section-level retrieval scoring coarser there.
- `applicability.date` is set only when a question asks about a dated version ("In March 2026…");
  "when did X change?" questions leave it null. No scorer reads this field.
- The human spot-check sample is drawn: 31 items, in `data/benchmark/review/spotcheck.json`
  (HH 11, FL 10, HN 10). **Still to do.**

## What a verifier must still do (per item)

1. Read the cited section in the frozen text (`scripts/show_corpus.py --doc <doc_id>`) and
   confirm the reference answer is correct and complete. Edit it if needed.
2. For `unanswerable`, search the **whole** corpus (`show_corpus.py --search <word>`) to
   confirm the answer is really absent.
3. For `ambiguous`, confirm a clarifying question is the right behavior. Several are
   deliberately underspecified ("How much notice do I need to give?") and have no gold
   section.
4. Check that `family_group` keeps paraphrases together. Ambiguous and audience/date items
   reuse the family of the direct item they vary.
5. Add your initials to `verified_by`, then move the item into `benchmark.jsonl`.
6. Items whose `notes` flag a judgement call need a team decision first, for example
   past-version questions answered from amendment history (`bmap-double-count`), the data
   storage table vs. policy text (`dc-laptop`), and state vs. W&M email monitoring
   (`p175-monitor`).

When the set is complete, run `benchmark_tools.py validate` and then `split` once, as the
README describes.
