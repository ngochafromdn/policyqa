# Reproduction log — 2026-12-19 (cloud CPU check)

Engineering check from a fresh clone of `main` at `c606e72`. **No results in this log
are benchmark results.** The generator was the mock provider throughout, and the 16 pilot
examples are still unverified.

## Machine

- Linux container, 4 vCPU, 15 GB RAM, **no GPU**; Python 3.13, Node 22.
- Key packages: torch 2.16.0 (PyPI build, run on CPU), sentence-transformers 6.3.0,
  transformers 5.27.1, rank-bm25 0.2.2, tiktoken 0.14.0, fastapi 0.168.3, anthropic 2.23.0.
- Network hosts needed for a first run: `huggingface.co`, `cas-server.xethub.hf.co`,
  `us.aws.cdn.hf.co` (model files) and `openaipublic.blob.core.windows.net` (tiktoken data).

## What was run and what happened

| Step | Command | Outcome |
|---|---|---|
| App tests | `python -m pytest -q` | 24 passed |
| Web build | `npm ci && npm run build` (in `web/`) | built |
| Browser checks | uvicorn `api.main:app` + `npm --prefix web test` | 3/3 passed (desktop, mobile, accessibility) |
| Local profile | `ask.py --config configs/local.yaml --set generation.provider=mock` | ran end to end |
| Indexes | `build_index.py configs/systems/proposed.yaml configs/systems/b3_dense_rag.yaml` | Proposed **185** chunks, B3 163 chunks; ~2.5 min on CPU |
| Proposed, mock LLM | `ask.py ... --config configs/systems/proposed.yaml --set generation.provider=mock` | hybrid retrieval, MaxP reranker and NLI support all loaded and ran; ~16–38 s per question on CPU |
| Mock eval | `run_eval.py --benchmark data/benchmark/pilot_examples.jsonl --split all` (B1, B3, Proposed, `--allow-unfrozen`) | all three runs completed |
| Scoring | `score.py --benchmark data/benchmark/pilot_examples.jsonl` | `report.md`, `summary.json`, `per_question.csv` produced |
| Grading export | `grading.py export --benchmark ... --graders HH FL HN --shared 5` | three sheets, KEY file and shared IDs produced |
| Validation | `benchmark_tools.py validate data/benchmark/pilot_examples.jsonl` | all 16 flagged "not human-verified", as expected |

Mock runs were deleted afterwards; none of them belong in any results table.

## Observations to follow up

1. **Chunk count differs from the README.** Proposed produced 185 section chunks here; the
   README (lab VM, Dec 15) says 190. B3 matches (163). Check this before `freeze.py`, since
   the frozen settings and corpus hash should describe the index actually evaluated.
2. **Wrong-audience retrieval still happens.** For "I'm on the faculty. Can I share my W&M
   password with a colleague?", Proposed reported `audience_filter_applied` but still ranked
   the Distance Education rule ("Students must never share…", audience not verified) first
   (rerank 0.985), just above the faculty/staff AUP (0.979). The mock generator cites S1, so
   a real model could make the same mistake. Consider verifying Distance Education's audience
   in `configs/metadata_overrides.yaml` and track this case in the failure analysis.
3. `score.py` and `grading.py` default to `data/benchmark/benchmark.jsonl`, which does not
   exist yet; pass `--benchmark` until it does.
4. Without the HF hosts listed above, model loading fails with an `OSError` after a ~3 min
   retry loop.

## Not done here (needs the team)

- Real generation (B2, B3, Proposed) with `claude-haiku-5-5`: needs a team member's API key,
  best run on the lab VM.
- Human verification of the pilot examples and the 300-question benchmark, the dev/test
  split, `freeze.py`, held-out runs, ablations, blind grading, failure analysis, report,
  slides and the demo rehearsal (see `docs/FINAL_PROJECT.md`).

---

# Reproduction log — 2026-12-19 (GPU check, NVIDIA GB10)

Engineering check on an aarch64 machine with an NVIDIA GB10 GPU (driver 580, CUDA 13.0),
Python 3.13. **Not benchmark results**: the generator was the mock provider.

- Install: `pip install torch --index-url https://download.pytorch.org/whl/cu130` first (the
  PyPI aarch64 wheel is CPU-only), then `requirements.txt` and `requirements-app.txt`.
  Versions: torch 2.14.1+cu130, transformers 5.27.1, sentence-transformers 6.3.0,
  tiktoken 0.14.0, rank-bm25 0.2.2, snowballstemmer 3.2.1, pymupdf 2.3.
- `pytest`: 32 passed (25 existing + 7 for the review tool).
- `build_index.py` (Proposed + B3): **15 s**. Proposed **190** chunks (matches the README; the
  cloud CPU run above got 185), B3 163 chunks. Python and tiktoken versions match the cloud run
  (torch differs, 2.14.1 vs 2.16.0, but chunking does not use it), so the 185/190 difference
  is still unexplained; compare `chunks.jsonl` across machines before `freeze.py`.
- `ask.py` Proposed with the mock LLM: the first question takes ~19–36 s (model loading); after
  that ~0.5 s per question (rerank ~0.4 s, NLI ~0.08 s). Peak GPU memory 2.7 GB.
- The wrong-audience case from observation 2 above reproduces: Distance Education ranks S1
  (0.985) over the faculty/staff AUP (0.979) for the faculty password question.
