# PolicyQA — a grounded RAG chatbot for William & Mary policies

Deep Learning final project (Huy Ha, Fangzhi Li, Hellen Nguyen).

Submission planning: [completion checklist](docs/FINAL_PROJECT.md),
[report outline](docs/REPORT_OUTLINE.md), and [demo guide](docs/DEMO.md).

**New application:** [local setup and Docker guide](docs/APP_SETUP.md),
[implementation report](docs/IMPLEMENTATION_REPORT.md), and
[equal three-person work plan](docs/TEAM_PLAN.md).

To run the React + FastAPI app with a local model:

```bash
bash scripts/start_local.sh
# Open http://127.0.0.1:8000
```

This uses a separate lightweight laptop profile, not the full Proposed research system.

![W&M Policy Assistant desktop interface](docs/images/app-desktop.png)
PolicyQA answers W&M policy questions with retrieval-augmented generation (RAG), cites the
policy sections it used, and asks for clarification or abstains when the evidence is not
enough. We test whether **section-preserving chunks, verified metadata, hybrid retrieval,
reranking, and support checks** improve correctness and evidence support over basic RAG (B3).

> **Benchmark status (Dec 19):** `data/benchmark/benchmark.jsonl` has 300 items (99 dev / 201
> test), each verified against the frozen corpus. See
> [docs/BENCHMARK_DRAFTS.md](docs/BENCHMARK_DRAFTS.md).
>
> **Original research status (Dec 15):** Ingestion (step 1) and retrieval (step 2) are done and checked on the
> lab VM. Generation (step 3), evaluation (step 4) and the chat UI (step 5) are written but
> **not yet run**. The benchmark has only 16 *example* questions, and none of them has been
> checked by a person yet. See [What's left](#whats-left).
>
> **Application update:** a React/TypeScript/Tailwind interface and FastAPI adapter now
> wrap the existing pipeline. Reliability regression tests, real-corpus lexical retrieval,
> frontend build, and desktop/mobile browser checks are documented in the implementation
> report. These are engineering checks, not completed held-out evaluation.

---

## 1. Setup

Works without `sudo` (tested on the `isc2358` lab VM, Python 3.12, CUDA GPU).

```bash
cd ~/policyqa
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

If `python3 -m venv` fails with an `ensurepip` error:
```bash
python3 -m venv --without-pip .venv && source .venv/bin/activate
curl -sS https://bootstrap.pypa.io/get-pip.py -o get-pip.py && python3 get-pip.py
python3 -m pip install -r requirements.txt
```

Every new terminal: `cd ~/policyqa && source .venv/bin/activate`.

**API key (only for steps 3–5).** Each person uses their own key; never put it in a file
in this repo.
```bash
export ANTHROPIC_API_KEY="sk-ant-..."          # default generator: claude-haiku-5-5
# or: export OPENAI_API_KEY="..." and add  --set generation.provider=openai generation.model=<name>
```
Any command accepts `--set generation.provider=mock` to run the whole pipeline with a fake
LLM (no key, no cost). Use that for checking that things run, never for results.

First runs download models from Hugging Face (~2.3 GB total): `BAAI/bge-base-en-v1.5`
(embedder), `BAAI/bge-reranker-base` (reranker), `cross-encoder/nli-deberta-v3-base`
(support check).

---

## 2. Repository layout

```
configs/
  default.yaml              all settings for the Proposed system (paths, crawl, chunking, models...)
  systems/                  B1, B2, B3, Proposed = small overrides of default.yaml
  ablations.yaml            incremental-addition and removal ablations
  metadata_overrides.yaml   human-verified audience/family per document
  offices.yaml              responsible office -> contact link used when the bot abstains
  frozen.json               (created by scripts/freeze.py before the held-out test run)
policyqa/
  ingest/      crawl.py, parse_html.py, parse_pdf.py, metadata.py, build_corpus.py, chunk.py
  retrieval/   index.py (BM25 + dense), retriever.py (RRF fusion + reranker), applicability.py
  generation/  llm.py (Anthropic / OpenAI-compatible / mock), prompts.py
  support/     verify.py (citation-ID validation + NLI claim support)
  pipeline.py  end-to-end systems B1/B2/B3/Proposed
  evaluation/  benchmark.py, runner.py, metrics.py, stats.py, grading.py, report.py
scripts/       command-line entry points (below)
app/chat_ui.py Gradio chat demo
data/
  raw/         frozen HTML/PDF snapshots (named by SHA-256)   <- the frozen corpus, do not delete
  corpus/      documents.jsonl, manifest.json, crawl_log.jsonl, crawl_exclusions.jsonl
  index/       chunks + embeddings (regenerable)
  benchmark/   pilot_examples.jsonl (16 examples), benchmark.jsonl (the real benchmark)
runs/          system outputs per run (outputs.jsonl + run_meta.json)
reports/       scored results (report.md, summary.json, per_question.csv)
grading/       blind grading sheets (the KEY file must not be opened by graders)
```

---

## 3. Pipeline, step by step

### Step 1: Ingestion (done; **do not re-crawl**)
`data/raw` + `data/corpus` are the **frozen corpus** (crawled 2026-12-15: 48 documents,
62,116 tokens, 60 exclusions). Everyone must use this copy so results are comparable.
Re-crawling would pick up any page changes since then.

```bash
python3 scripts/show_corpus.py                                   # list documents
python3 scripts/show_corpus.py --doc acceptable-use-faculty-staff  # parsed text + metadata
python3 scripts/show_corpus.py --exclusions                      # what was skipped and why
python3 scripts/show_corpus.py --search password                 # which docs mention a word
# only if the team decides to rebuild the corpus:
#   python3 scripts/crawl.py && python3 scripts/build_corpus.py
```
Scope: Policy Library categories *Academics & Student Life*, *IT & Security*, *Campus
Grounds & Facilities*, plus official PDFs linked from them (one state DHRM PDF on
electronic communications is included on purpose; see `crawl.pdf_allow_hosts`).
Dates are kept as separate fields (effective / last updated / last reviewed / next review);
unparseable values like "Early 2000s" stay unknown. Audience is *verified* only from an
explicit title ("…for Students") or `metadata_overrides.yaml`; other guesses are stored but
never used for filtering.

### Step 2: Chunking + retrieval (done)
```bash
python3 scripts/build_index.py configs/systems/proposed.yaml configs/systems/b3_dense_rag.yaml
python3 scripts/search.py "I'm on the faculty. Can I share my W&M password with a colleague?" --show-text
python3 scripts/search.py "..." --config configs/systems/b3_dense_rag.yaml
python3 scripts/search.py "..." --set retrieval.reranker.window_tokens=null   # any setting can be overridden
```
- Proposed: section-preserving chunks (200–500 tokens, heading paths, list lead-ins carried
  over) → 190 chunks. B3: fixed 512-token chunks, 64 overlap → 163 chunks.
- Hybrid = BM25 + dense (bge-base) fused with reciprocal rank fusion, then cross-encoder
  reranking (bge-reranker-base) of the top 30 to the top 5.
- Reranker scores long chunks in ~256-token windows and keeps the max (MaxP); without it,
  item 6 of the faculty/staff AUP was truncated away (rerank 0.09 → 0.98 with windows).
- Audience filter only when the question states an audience **and** the document's audience
  is verified. If the question has no audience and the evidence comes from a policy family
  with verified audience variants (the two AUPs), the system asks a clarifying question.

### Step 3: Generation + support checks (written, not yet run)
```bash
python3 scripts/ask.py "I'm on the faculty. Can I share my W&M password with a colleague?"
python3 scripts/ask.py "..." --config configs/systems/b3_dense_rag.yaml
python3 scripts/ask.py "..." --json            # full record incl. per-claim support scores
```
| System | Config | What it is |
|---|---|---|
| B1 | `systems/b1_bm25.yaml` | BM25-ranked baseline chunks, no LLM |
| B2 | `systems/b2_closed_book.yaml` | same LLM, no retrieval |
| B3 | `systems/b3_dense_rag.yaml` | dense top-5 over 512/64 chunks; same prompt, answer format, citation rules and 5-passage budget as Proposed |
| Proposed | `systems/proposed.yaml` | all modules |

The LLM returns JSON claims, each citing `[S1]`–`[S5]`. Proposed then drops citations to
sources that were not supplied, checks every claim against its cited passages with an NLI
model, and returns a **limited** answer (supported claims + office link) or **abstains** when
claims are unsupported. Decisions: `answer | limited | clarify | abstain` (`retrieval_only` for B1).

### Step 4: Benchmark + evaluation (written, not yet run)
See [Benchmark workflow](#4-benchmark-workflow) and [Evaluation workflow](#5-evaluation-workflow).

### Step 5: Chat UI (written, not yet run)
```bash
python3 app/chat_ui.py --share          # --share prints a public gradio.live link (VM has no browser)
python3 app/chat_ui.py --set generation.provider=mock   # offline demo
```
Or from your laptop: `ssh -L 7860:localhost:7860 hha@<vm>` then open http://localhost:7860.

---

## 4. Benchmark workflow

Targets from the proposal (300 human-checked questions, split 1:2 dev/test):

| Category | `category` value | Target | Gold decision |
|---|---|---|---|
| Direct lookups | `direct` | 120 | answer |
| Multi-section / exceptions | `multi_exception` | 60 | answer |
| Audience / date | `audience_date` | 45 | answer (or abstain for past-version questions) |
| Unanswerable | `unanswerable` | 45 | abstain |
| Ambiguous | `ambiguous` | 30 | clarify |

One JSON object per line in `data/benchmark/benchmark.jsonl`. Copy the format of
`data/benchmark/pilot_examples.jsonl`:

```json
{"id": "q0001",
 "question": "Can faculty share their W&M password with a colleague?",
 "category": "direct",
 "family_group": "aup-passwords",
 "gold_decision": "answer",
 "reference_answer": "No. Item 6 of the Acceptable Use Policy for Faculty & Staff ...",
 "gold_sections": ["acceptable-use-faculty-staff::(intro)"],
 "evidence_spans": [{"doc_id": "acceptable-use-faculty-staff", "text": "shall not be shared with others"}],
 "applicability": {"audience": "faculty_staff", "date": null},
 "drafted_by": "human", "verified_by": ["FL"], "notes": ""}
```

Rules:
- **`gold_sections`** use `doc_id::section key`. List the valid keys with
  `python3 scripts/benchmark_tools.py sections --doc <doc_id>`.
- **`evidence_spans`**: always add the exact sentence(s). Some policies have no headings
  (e.g. the faculty/staff AUP is one `(intro)` section), so section-level Recall@5 is
  coarse there; span recall is the finer check.
- **`family_group`**: give paraphrases and questions about the same rule the same group.
  The split keeps whole groups together so dev questions don't leak into test.
- **Unanswerable**: check against the *whole* corpus (`show_corpus.py --search ...`) that
  the answer really isn't there. Pointer-only pages (`honor-code`, `student-handbook`,
  `ferpa`, `good-griffin`, `event-alcoholic`, `open-flames`, `tent-platform-amusement`,
  `athletics-interest`) only link elsewhere, so questions about their actual rules are unanswerable.
- **Review the 300 drafts with the review tool**: `python3 scripts/review_benchmark.py serve --reviewer <INITIALS>`
  (see [docs/BENCHMARK_DRAFTS.md](docs/BENCHMARK_DRAFTS.md#review-tool)). It fixes the dev/test split
  in `data/benchmark/review/plan.json` and writes `benchmark.jsonl` with `build`.
- **Drafted items** must be checked and edited by a person, then get initials in `verified_by`:
  ```bash
  python3 scripts/benchmark_tools.py draft --doc smoking --n 8 --out data/benchmark/drafts_smoking.jsonl
  ```
- The 16 pilot examples are **not verified** (`verified_by: []`).
  Check them against the live policy before using any of them.

Validate, then split once the set is complete:
```bash
python3 scripts/benchmark_tools.py validate data/benchmark/benchmark.jsonl
python3 scripts/benchmark_tools.py split    data/benchmark/benchmark.jsonl   # grouped, stratified 1:2 dev/test
```

---

## 5. Evaluation workflow

```bash
# (a) development runs: iterate freely on the dev split
python3 scripts/run_eval.py --split dev --system configs/systems/b1_bm25.yaml \
    configs/systems/b2_closed_book.yaml configs/systems/b3_dense_rag.yaml configs/systems/proposed.yaml
python3 scripts/score.py --runs runs/*_dev --out reports/dev

# (b) freeze model IDs, prompts, settings and the corpus hash BEFORE touching test
python3 scripts/freeze.py configs/systems/*.yaml

# (c) held-out runs (refuses to run if anything changed since the freeze)
python3 scripts/run_eval.py --split test --system configs/systems/b1_bm25.yaml \
    configs/systems/b2_closed_book.yaml configs/systems/b3_dense_rag.yaml configs/systems/proposed.yaml
python3 scripts/run_eval.py --split test --ablations configs/ablations.yaml

# (d) blind grading: every grader gets the same >=50 shared questions + a share of the rest
python3 scripts/grading.py export --runs runs/*_test --graders HH FL HN --shared 50 --out grading/test
#     fill correctness_0_1_2 (0 incorrect, 1 partial, 2 complete) + other columns in your CSV
python3 scripts/grading.py agreement --sheets grading/test/grading_*.csv \
    --key grading/test/KEY_do_not_open_until_grading_done.json

# (e) final report with human grades
python3 scripts/score.py --runs runs/*_test --grades grading/test/grading_*.csv \
    --key grading/test/KEY_do_not_open_until_grading_done.json --out reports/test
```

Runs are resumable: re-running skips questions already in `runs/<name>/outputs.jsonl`.
Add `--limit 5` for a quick check.

What `score.py` reports (`reports/<name>/report.md`, `summary.json`, `per_question.csv`):
- **Retrieval** (answerable items): section-level Recall@5, Hit@5, MRR, evidence-span Recall@5.
- **Human correctness** 0/1/2; mistaken abstentions on answerable questions are scored 0 automatically.
- **Claim support / citation support / citation coverage**, scored post hoc by the *same* NLI
  model for every system (so B3 is judged the same way even though it has no support module).
- **Abstention** precision/recall, false abstentions, appropriate clarifications, coverage.
- **Efficiency**: median/p95 latency, tokens, API cost (fill `price_*_per_mtok` in `default.yaml`).
- **Paired differences vs B3** with 95% cluster-bootstrap CIs (clustered by `family_group`)
  and a sign-flip p-value, plus the proposal's success criterion (higher held-out correctness
  and fewer unsupported claims than B3).
- **RAGAs-style diagnostics** (faithfulness, answer relevancy, context precision/recall) and
  their Spearman correlation with human scores.
- `per_question.csv` has automatic failure-type suggestions (retrieval, applicability,
  unsupported_claim, decision) to start the failure analysis; humans confirm them and add
  `exception` failures.

### Open-weight runs on a GPU host (as used for the report)

The report's results use Qwen3 (1.7B/4B/8B/14B) served with vLLM 0.35 and a Gemma 4 31B judge.

```bash
ENV=~/envs/pqa bash scripts/setup_vllm_env.sh            # vLLM + requirements

# dev / test runs: serve one generator, run several systems against it (thinking off, JSON schema)
PY=~/envs/pqa/bin/python VLLM=~/envs/pqa/bin/vllm \
  scripts/run_vllm_eval.sh Qwen/Qwen3-8B /path/to/Qwen3-8B 0.6 dev b1_bm25 b2_closed_book b3_dense_rag proposed
# held-out split with the frozen configuration, plus the ablations
STRICT=1 PY=... VLLM=... scripts/run_vllm_eval.sh Qwen/Qwen3-8B /path/to/Qwen3-8B 0.45 test \
  b1_bm25 b2_closed_book b3_dense_rag proposed ab:Proposed-support ab:B3+sections

# correctness judge (0/1/2), then scoring with judge grades
scripts/serve_judge.sh /path/to/gemma-4-31B-it-qat-w4a16-ct 8200 &
python scripts/llm_judge.py --runs runs/*_test_qwen3-8b --base-url http://127.0.0.1:8200/v1 \
    --model google/gemma-4-31B-it-qat-w4a16-ct
python scripts/score.py --runs runs/*_test_qwen3-8b --llm-judge --out reports/test_qwen3-8b

# how the support checker was chosen (dev set; see the script's docstring)
python scripts/compare_checkers.py collect && python scripts/compare_checkers.py label && \
  python scripts/compare_checkers.py score && python scripts/compare_checkers.py report
```

Chatbot with the Proposed system on vLLM: see `configs/app_proposed_vllm.yaml`.

---

## 6. What's left

| Task | Owner (suggested) | Notes |
|---|---|---|
| Run step 3 (`ask.py`) with a real key; sanity-check B1–B3/Proposed | Huy | then choose and freeze the generator |
| ~~Verify the benchmark~~ done: 300 items, 99 dev / 201 test | — | [docs/BENCHMARK_DRAFTS.md](docs/BENCHMARK_DRAFTS.md) |
| Optional spot-check: 31 sampled items | all (~10 each) | `review_benchmark.py serve --reviewer <INITIALS>`, then *My spot-check items* |
| Dev runs + `score.py`; fix obvious issues | Huy | proposal: "if simple lookups perform well, prioritize exceptions, applicability, unanswerable" |
| `freeze.py`, held-out runs, ablations | Huy | |
| Blind grading (>=50 shared questions double-graded) + agreement | Hellen + Fangzhi | do not open the KEY file until done |
| Failure analysis (10–20 analysed failures), report, slides | all | |
| Chat UI demo | Hellen | `app/chat_ui.py` |

## 7. Findings so far (for the report)

- Corpus: 48 documents, 62,116 tokens (tiktoken cl100k_base); 60 exclusions = 54 links
  outside the three categories, 3 PDFs on non-allowlisted hosts (SACSCOC, IEEE), 2 broken
  W&M links (HTTP 404), 1 scanned PDF with no text layer (sustainability policy, OCR not applied).
- 9 Policy Library pages are pointers only (28–69 tokens), e.g. Honor Code → Student Handbook.
- The DHRM social-media PDF has a two-column table layout; its text is complete but some
  section labels are rough (e.g. "or Consultants").
- Retrieval: long chunks were truncated by the 512-token reranker (item 6 of the faculty/staff
  AUP at the end of a 469-token chunk: rerank 0.09). MaxP windows fixed it (0.98).
- Wrong-audience risk: the Distance Education policy ("students must never share their
  password") ranks first for a faculty password question; its audience is not verified, so
  it is not filtered. Measure how often this misleads the generator.

## 8. Reproducibility checklist

- Frozen corpus: `data/raw/` + `data/corpus/manifest.json` (SHA-256 per document).
- `configs/frozen.json` records model IDs, prompt hashes, settings and corpus hash.
- Every run stores its full config, config hash, package versions and GPU in `run_meta.json`.
- Seeds: `seed: 13` in `default.yaml` (benchmark split, bootstrap, grading-sheet shuffle).
