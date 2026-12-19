# Model-drafted benchmark candidates (unverified)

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

**None of these is human-verified** (`verified_by: []`), and none may be used for results
until a person has checked it. They are not in `benchmark.jsonl` on purpose.

## What was checked automatically

- Every `evidence_spans` text appears verbatim (after the repo's `norm_for_match`
  normalization) inside one of the item's `gold_sections` in `data/corpus/documents.jsonl`.
- Every `gold_sections` key exists (`benchmark_tools.py validate` reports only
  "not human-verified").
- No duplicate questions. 39 of the 48 documents are covered; the 9 pointer-only pages
  appear only in `unanswerable` items.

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
