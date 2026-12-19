"""Run: python -m uvicorn api.main:app --host 127.0.0.1 --port 8000."""
from __future__ import annotations

import os
import threading
from pathlib import Path
from uuid import uuid4

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from policyqa.config import ROOT, load_config
from policyqa.pipeline import PolicyQA
from policyqa.presentation import public_answer


class HistoryTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=2000)
    answer: str = Field(min_length=1, max_length=6000)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=2000)
    history: list[HistoryTurn] = Field(default_factory=list, max_length=3)

    @field_validator("question")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Enter a policy question.")
        return value.strip()


class BodyLimit:
    """Bound request bodies before JSON parsing; no chat payload is logged or persisted."""
    def __init__(self, app, limit=32768):
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        if scope["method"] == "POST":
            messages, size = [], 0
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                size += len(message.get("body", b""))
                if size > self.limit:
                    return await JSONResponse({"detail": "Request is too large."}, status_code=413)(scope, receive, send)
                messages.append(message)
                if not message.get("more_body", False):
                    break
            async def replay():
                return messages.pop(0) if messages else await receive()
            return await self.app(scope, replay, send)
        return await self.app(scope, receive, send)


def app_config():
    cfg = load_config(os.getenv("POLICYQA_CONFIG", "configs/local.yaml"))
    for env, key in (("POLICYQA_MODEL", "model"), ("POLICYQA_BASE_URL", "base_url")):
        if os.getenv(env):
            cfg["generation"][key] = os.environ[env]
    return cfg


def create_app(cfg=None, engine_factory=PolicyQA):
    cfg = cfg or app_config()
    if cfg["system"]["type"] != "rag":
        raise ValueError("The user app requires a retrieval-augmented system.")
    app = FastAPI(title="W&M Policy Assistant", version="0.2.0")
    app.add_middleware(BodyLimit)
    lock = threading.Lock()
    engine = None

    @app.middleware("http")
    async def headers(request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'"
        )
        return response

    @app.get("/api/health")
    def health():
        g = cfg["generation"]
        ready = False
        message = "Start the model server and download the configured model. See docs/APP_SETUP.md."
        if g["provider"] == "mock":
            ready, message = True, "Mock mode: interface checks only, not real policy advice."
        elif g["provider"] == "openai" and g.get("base_url"):
            try:
                key = os.getenv("OPENAI_API_KEY", "not-needed")
                r = httpx.get(g["base_url"].rstrip("/") + "/models", timeout=3,
                              headers={"Authorization": f"Bearer {key}"})
                r.raise_for_status()
                ready = any(m.get("id") in (g["model"], g["model"] + ":latest")
                            for m in r.json().get("data", []))
                if ready:
                    message = "Model server connected. First answers may take longer while models load."
            except (httpx.HTTPError, ValueError, TypeError, AttributeError):
                pass
        else:
            ready = bool(os.getenv("ANTHROPIC_API_KEY" if g["provider"] == "anthropic" else "OPENAI_API_KEY"))
            message = "Provider configured; availability is checked when answering." if ready else message
        return {"status": "ready" if ready else "setup_required", "model": g["model"],
                "mode": g["provider"], "profile": cfg["system"]["name"], "message": message,
                "corpus_notice": "Answers use the frozen December 15, 2026 corpus of 48 documents. Coverage is limited; sources may have changed.",
                "privacy_notice": "The app does not save chats on the server. Recent turns are sent to the configured model for follow-ups."}

    @app.post("/api/chat")
    def chat(body: ChatRequest):
        nonlocal engine
        if not lock.acquire(blocking=False):
            raise HTTPException(503, "The assistant is answering another question. Please try again shortly.")
        try:
            if engine is None:
                engine = engine_factory(cfg)
            resp = engine.answer(body.question, history=[(t.question, t.answer) for t in body.history])
            return {"id": str(uuid4()), "mode": cfg["generation"]["provider"],
                    **public_answer(resp, engine.docs)}
        except Exception:
            # Never return exception text: SDK errors may include user content or credentials.
            raise HTTPException(503, "The assistant couldn't complete this request. Check the local model server and retry.") from None
        finally:
            lock.release()

    dist = ROOT / "web" / "dist"
    if (dist / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

    @app.get("/", include_in_schema=False)
    def index():
        if not (dist / "index.html").exists():
            raise HTTPException(503, "Build the frontend first: cd web && npm ci && npm run build")
        return FileResponse(dist / "index.html")

    return app


app = create_app()
