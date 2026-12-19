# Run W&M Policy Assistant

## Easiest on this Mac

On this Mac, double-click **Start Policy Assistant.command** in the project folder.
Or run this from a terminal:

```bash
bash scripts/start_local.sh
```

Open **http://127.0.0.1:8000**. Keep the terminal open; press Ctrl+C to stop.
The launcher installs app dependencies, builds the frontend, starts Ollama if needed,
fetches the model if missing, and configures an 8,192-token context. It uses an
installed Ollama or the official portable compatibility copy in `.local/ollama-compat/` on this machine.
No paid API key is needed. The first answer can take a few minutes.

If Apple Metal initialization stalls, stop the app and use the CPU fallback:

```bash
POLICYQA_CPU=1 bash scripts/start_local.sh
```

CPU inference is slower. On this macOS 14.2.1/M1 machine, the official 0.40.24 runtime
stalled during Metal initialization; an official portable 0.18.0 compatibility runtime
was also installed locally. Model files are shared, so this did not require a second
generator download. Prefer a supported current runtime on other machines.

On a new Mac/Linux computer, first install Python 3.11+, Node.js 22.12+ (prefer LTS),
and [Ollama](https://ollama.com/download). Allow at least 5 GB of free disk space;
the generator download alone is about 1.9 GB. Actual RAM and speed requirements
vary. The lightweight profile is intended for laptops; it is not the full research system.
The portable runtime and downloaded models are intentionally excluded from Git.

The local model is [Qwen2.5 3B](https://ollama.com/library/qwen2.5:3b), served through
[Ollama's OpenAI-compatible API](https://docs.ollama.com/api/openai-compatibility).
The model has its own license. Pin and record the model digest for experiments.

## Another machine: Docker Compose

Install Docker with Compose, then run:

```bash
docker compose up --build
```

Open **http://localhost:8000** after the model download finishes. The model stays in
Docker's `models` volume for reuse. `docker compose down` stops the app while retaining
that volume. This CPU-only configuration favors portability; on Apple Silicon,
native Ollama is preferable for GPU acceleration. The Compose configuration passes validation, but container startup was not tested
because the Docker daemon was unavailable on this machine.

## Existing OpenAI-compatible model server

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-app.txt
npm --prefix web ci
npm --prefix web run build
export POLICYQA_BASE_URL=http://127.0.0.1:11434/v1
export POLICYQA_MODEL=your-model-id
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

Choose a model that supports JSON responses and a context of at least 8,192 tokens.
If that server requires authentication, set `OPENAI_API_KEY` in the server environment.
Never put credentials in frontend code or `VITE_*` variables. Health checks verify
that the configured model appears in `/v1/models`; a real chat tests generation.

## Development and testing

In separate terminals:

```bash
.venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --no-access-log
npm --prefix web run dev
```

Vite proxies `/api` to FastAPI, so no permissive CORS setting is needed. For the built
app, FastAPI serves both the frontend and API on port 8000.

```bash
.venv/bin/python -m pip install pytest httpx
.venv/bin/python -m pytest -q
npm --prefix web run build
npm --prefix web test
```

Browser tests use installed Google Chrome and a running app on port 8000. They use
explicit HTTP fixtures for reliable UI checks; they are not model-quality results.

## What is and is not included

- Existing `PolicyQA.answer()` remains the backend; this app does not replace RAG.
- `configs/local.yaml`: section chunks, English-stemmed BM25, verified-audience preference,
  local generation, and LLM support checks. The same small model generates and
  judges claims; correlated errors remain possible.
- `configs/systems/proposed.yaml`: full hybrid retrieval, reranking, and NLI research
  profile. Install `requirements.txt`, set `POLICYQA_CONFIG` to this path, and override
  its provider/model configuration deliberately before using a local server.
- API replies expose only the public view, not raw generation or provider credentials.
- History is in browser memory by default, with opt-in local storage and clear controls.
  Helpful/not-helpful feedback is local to the conversation, not collected remotely.
- There is no PostgreSQL dependency: the 48-document corpus already has a local index,
  and the app does not need accounts or server-side chat storage.
- The eight topic areas are navigation prompts, not a promise of complete coverage.
  Preserve the frozen evaluation corpus. Additional official materials should be added
  as a separate versioned application corpus and verified before claiming coverage.

## Deployment boundary

This is a local research app, not a public multi-user service. It serializes inference
and returns a retry message when busy. Request size and history are bounded. If hosting
publicly, first add TLS, authentication, per-user quotas, monitoring, a privacy policy,
and a reviewed corpus-update process. Do not expose Ollama directly to the internet.
Human usability testing and the proposal's held-out evaluation remain outstanding.
