# PolicyQA implementation report — working draft

**Team:** Huy Ha, Fangzhi Li, Hellen Nguyen  
**Status:** implementation and engineering validation; held-out policy-quality results pending.

## Aim and scope

PolicyQA helps William & Mary students, faculty, and staff understand policy text with
citations, clarification, and abstention. It is an informational student project, not
an authorized university decision-maker. The supplied two-page proposal defines the
research comparison: B1 BM25, B2 closed book, B3 dense RAG, and the full Proposed system.
The application is an additional interface to that existing pipeline.

The frozen research corpus contains 48 documents and 62,116 tokens, collected on
December 15, 2026. Broader application navigation includes housing, financial aid,
registration, employment, and campus life, but these categories do not imply complete
coverage. The app explicitly acknowledges missing evidence and corpus freshness limits.

## Core chatbot changes

1. Added the requested professional, accessible W&M assistant behavior: official
   evidence only, no invented deadlines or contacts, minimal personal information,
   clarification when needed, and no individual policy determinations.
2. Introduced claim section labels for direct answer, explanation, and next steps.
   The public view obtains source titles, sections, pages, links, and dates from the
   corpus, not model-written URLs. General next-step guidance is identified separately.
3. Corrected citation rendering so rejected citation IDs cannot be displayed again.
   Unsupported claims are removed from limited replies and abstentions expose no
   supporting sources for discarded claims.
4. Hardened JSON parsing and claim validation. Invalid types or malformed responses
   produce a controlled abstention instead of crashing. Source text cannot close its
   XML wrapper, and prompt instructions treat retrieved text/history as untrusted data.
   These measures reduce failure modes; they do not prove prompt-injection immunity.
5. Included support-judge calls in reported token usage and cost. Avoided retrying
   permanent API-status failures as if they were transient errors.
6. Corrected embedding-cache metadata checks so changed passage prefixes do not
   silently reuse stale embeddings.

## Local runtime versus research configuration

The laptop profile uses section chunks, English-stemmed BM25, verified audience
handling with a 1.5× preference for verified matching audiences, a small local generator, and LLM claim support checks. A concrete regression
probe found that unstemmed retrieval omitted the faculty/staff password-sharing rule
from its top five; stemming recovered the relevant chunk at rank five, and the explicit
audience preference moved it to rank one. This is one
engineering probe, not evidence of a general Recall@5 improvement.

The local profile is deliberately named `local_bm25_rag`, not Proposed. The proposal's
full hybrid/dense/reranker/NLI configuration remains available. Both the local profile
and any changed research prompts must be evaluated and frozen before final testing.
A small generator judging its own claims can share the same errors; this is a limitation,
not an independent guarantee of factuality.

## Live local-model checks and remaining weakness

The first real-model smoke run correctly abstained on an unsupported scholarship
renewal deadline (about 82 seconds) and requested an audience for an ambiguous
password question (about 0.2 seconds through the applicability gate). It also made an
unnecessary clarification request for an explicitly faculty-scoped password question.
An audience-ranking adjustment alone did not eliminate that generation error.

The local profile therefore has a narrow recovery path: if the model asks again for
an audience the user already supplied, and a verified matching-audience source has a
relevant excerpt, the app displays the **literal source text as a limited reply**.
It does not claim to have synthesized a confident interpretation. This fallback is
separate from the Proposed research profile and requires its own evaluation.
The failure and reruns are retained under `reports/local_smoke*.json`; environment,
model digest, package versions, and prompt hashes are in `reports/local_environment.json`.
The final live rerun returned the exact faculty/staff password-sharing rule (item 6),
cited as S1 and explicitly labeled limited, in 30.5 seconds.
These are small engineering probes, not held-out correctness scores.

The local model runs through Ollama's OpenAI-compatible API. An older official portable
runtime was needed for this Mac's Metal initialization; CPU fallback is documented.
Generation is slow on this memory-constrained 8 GB machine. Running the same API on a
stronger machine is supported, but no speed or accuracy improvement is claimed without tests.

## Application

React, TypeScript, and Tailwind provide a forest-green, gold, and cream interface.
FastAPI calls the existing `PolicyQA.answer()` method and serves the built frontend.
Features include topic suggestions, three-turn follow-up context, cited source cards,
copying, feedback, collapsible conversation history, loading/cancellation/error states,
and connection/setup guidance. Conversation storage is opt-in and local to the browser.
Feedback is retained only with that conversation; no remote analytics are implied.

The API bounds questions, history, and request size; keeps credentials server-side;
redacts provider exceptions; serializes inference; and disables caching of responses.
No database is required for the current corpus or local-history design. This is a
local prototype, not a publicly deployed multi-user service.

## Engineering validation

- 25 automated Python regression/API tests passed, including real corpus BM25 retrieval.
- TypeScript checks and the frontend production build passed.
- Three Chrome browser tests passed for desktop/mobile chat, citations, follow-up
  history, feedback, saved history, clearing, errors, and privacy dialog controls.
- Automated axe checks found no WCAG 2 A/AA or 2.1 AA violations in the tested views
  after correcting muted-text contrast. This is not a full accessibility certification.
- Desktop and mobile screenshots were inspected; mobile horizontal overflow was checked.

Browser tests use explicit response fixtures. They do not demonstrate model accuracy.
Real-model checks, when recorded, belong in a separate smoke-test record. Docker
configuration validation is distinct from successfully building/running containers.

## Remaining research evidence

The pilot set contains only 16 unverified example questions. The proposal targets
300 human-checked questions with grouped dev/test splits, blind human correctness
ratings, at least 50 shared test questions, ablations, paired uncertainty intervals,
and categorized failures. Those activities remain necessary before claiming that
Proposed improves over B3. Do not fill final performance tables with mock outputs or
engineering-test pass rates.

## Team contributions

See [the equal three-person work plan](TEAM_PLAN.md). Each member is assigned one-third
of benchmark authoring, cross-review, grading, failure analysis, writing, and presenting,
with complementary engineering responsibilities. These are planned responsibilities;
replace them with confirmed contributions and evidence in the submission version.

## Reproduction and sources

See [APP_SETUP.md](APP_SETUP.md) for native and Docker setup, model prerequisites,
privacy behavior, and exact test commands. The proposal is the user-supplied
`WM_Policy_Chatbot_Proposal_ICLR2023.pdf`; it has not been redistributed in the repository.
Implementation references: [FastAPI](https://fastapi.tiangolo.com/),
[Vite](https://vite.dev/guide/), [Tailwind](https://tailwindcss.com/docs/installation/using-vite),
and [Ollama's API](https://docs.ollama.com/api/openai-compatibility).
