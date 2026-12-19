# Final project completion checklist

This checklist separates existing artifacts from work that still needs evidence.
Confirm the course rubric, deadline, report length, slide requirements, and submission
format before treating it as the final submission plan.

## Current evidence

- Source code, configurations, and frozen HTML/PDF snapshots are included.
- The corpus contains 48 documents; the manifest reports 62,116 tokens.
- The crawl exclusion log contains 59 entries. The manifest also records ingestion
  exclusions; these are distinct stages, so retain both when reporting totals.
- There are 16 pilot examples. They are drafts, not a human-verified benchmark.
- The original README records ingestion and retrieval checks on the lab VM.
- Local preparation checked Python syntax only; generation, model loading, evaluation,
  and the UI still require runtime verification.

## Completion gates

### 1. Reproduce the system

- [ ] Install dependencies in an isolated environment on the target machine.
- [ ] Build Proposed and B3 indexes from the frozen corpus using README commands.
- [ ] Confirm the configured generator model is available to the team's account.
- [ ] Run a mock smoke check, then real generation for B2, B3, and Proposed.
- [ ] Exercise B1 retrieval and each answer decision: answer, limited, clarify, abstain.
- [ ] Record commands, package versions, hardware, model IDs, and observed failures.

### 2. Prepare evaluation data

- [ ] Verify pilot questions against the frozen source text and record human initials.
- [ ] Complete the proposed 300-question set, or document an instructor-approved scope.
- [ ] Check exact evidence spans, valid section IDs, and whole-corpus unanswerability.
- [ ] Keep paraphrases and related rules in the same family group.
- [ ] Validate and create the grouped dev/test split once.

### 3. Collect defensible results

- [ ] Run development evaluation and resolve failures before freezing settings.
- [ ] Freeze configurations, prompts, models, and corpus before held-out evaluation.
- [ ] Run B1, B2, B3, Proposed, and planned ablations on held-out data.
- [ ] Complete blind human grading with at least 50 shared questions and agreement.
- [ ] Produce reports with correctness, retrieval, support, decisions, latency, and cost.
- [ ] Inspect 10–20 failures and compare Proposed with B3 using paired statistics.
- [ ] Keep mock outputs out of performance tables; report missing measurements honestly.

### 4. Package the submission

- [ ] Fill the [report outline](REPORT_OUTLINE.md) with measured results and citations.
- [ ] Prepare slides covering motivation, methods, comparison, results, and limitations.
- [ ] Rehearse the [demo](DEMO.md) on the submission machine.
- [ ] State each member's actual contributions and any required AI-use disclosure.
- [ ] Include reproducibility commands and verify links from a fresh checkout.
- [ ] Confirm repository visibility/access and the exact submission commit.

Do not mark human verification, grading, or experiments complete based on generated
text or syntax checks. The remaining scope depends on the course requirements.
