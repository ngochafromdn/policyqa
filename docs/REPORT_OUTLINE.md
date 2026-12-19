# PolicyQA report outline

Working outline only. No held-out performance results have been supplied.

See the [implementation draft](IMPLEMENTATION_REPORT.md) for completed engineering
work and the [equal team plan](TEAM_PLAN.md) for the proposed one-third allocation.

## Abstract

Describe the policy QA task, frozen corpus, proposed method, evaluation design, and
measured findings. Write the findings after completing experiments.

## Problem and research question

Can section-preserving chunks, verified applicability metadata, hybrid retrieval,
reranking, and claim-support checks improve correctness and evidence support over
a dense RAG baseline for William & Mary policy questions?

Explain why audience-specific rules, exceptions, missing policy text, and ambiguous
questions matter. Define the supported scope and intended users.

## Data and benchmark

Describe the three policy categories, crawl date, 48 documents, parsing, exclusions,
pointer-only pages, and frozen snapshots. Explain metadata verification, exact
evidence spans, category counts, family grouping, and human verification. Report
actual dev/test counts, not just the proposed targets.

## Method

Explain section and fixed-size chunking, BM25/dense retrieval, reciprocal rank fusion,
MaxP reranking, applicability handling, generation, citations, NLI support checks,
and answer/limited/clarify/abstain decisions. Reference the final frozen configuration.

## Experimental design

Compare B1 BM25, B2 closed-book generation, B3 dense RAG, and Proposed. Keep the
generator and evidence budget aligned where applicable. Specify ablations, grading
rubric, blinding, shared grading, agreement, seeds, hardware, and statistical methods.

## Results — pending experiments

| System | Human correctness | Span Recall@5 | Unsupported-claim rate | Median latency | API cost |
|---|---|---|---|---|---|
| B1 | Pending | Pending | N/A: no generated claims | Pending | N/A: no generation |
| B2 | Pending | N/A: no retrieval | Pending | Pending | Pending |
| B3 | Pending | Pending | Pending | Pending | Pending |
| Proposed | Pending | Pending | Pending | Pending | Pending |

Define denominators and units. Include uncertainty for paired comparisons, abstention
and clarification metrics, category breakdowns, ablations, and grader agreement.
Do not infer improvements from architecture alone.

## Failure analysis and limitations

Analyze retrieval misses, wrong-audience evidence, missed exceptions, unsupported
claims, and inappropriate decisions. Include question IDs and source excerpts.
Discuss corpus coverage, pointer pages, PDF parsing, NLI limitations, benchmark size,
model reproducibility, and the difference between current policy advice and the frozen corpus.

## Conclusion, contributions, and references

Answer the research question using measured evidence. List actual team contributions,
required disclosures, policy sources, model references, and methodological references.
Append exact reproduction commands, configuration identifiers, and grading details.
