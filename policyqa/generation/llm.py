"""Thin LLM client: Anthropic, any OpenAI-compatible server (OpenAI, vLLM, Ollama), or a mock.

Every call returns text + token usage + latency so runs can report tokens and API cost.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass

from ..textutils import bm25_tokenize, split_sentences


@dataclass
class LLMResult:
    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    model: str


class LLM:
    def __init__(self, gcfg: dict):
        self.g = gcfg
        self.provider = gcfg["provider"]
        self.model = gcfg["model"]
        self._client = None

    def _get_client(self):
        if self._client is not None:
            return self._client
        if self.provider == "anthropic":
            import anthropic
            self._client = anthropic.Anthropic(timeout=self.g["timeout_seconds"], max_retries=0)
        elif self.provider == "openai":
            import openai
            kw = {"timeout": self.g["timeout_seconds"], "max_retries": 0}
            if self.g.get("base_url"):
                kw["base_url"] = self.g["base_url"]
                kw["api_key"] = os.environ.get("OPENAI_API_KEY", "not-needed")
            self._client = openai.OpenAI(**kw)
        return self._client

    def complete(self, system: str, user: str, json_mode: bool = True,
                 max_tokens: int | None = None, schema: dict | None = None) -> LLMResult:
        mt = max_tokens or self.g["max_tokens"]
        t0 = time.perf_counter()
        if self.provider == "mock":
            text = mock_generate(system, user)
            return LLMResult(text, len(user) // 4, len(text) // 4, time.perf_counter() - t0, "mock")
        client = self._get_client()
        if self.provider == "anthropic":
            resp = _retry(lambda: client.messages.create(
                model=self.model, system=system, max_tokens=mt, temperature=self.g["temperature"],
                messages=[{"role": "user", "content": user}]), tries=self.g.get("retry_attempts", 4))
            text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
            return LLMResult(text, resp.usage.input_tokens, resp.usage.output_tokens,
                             time.perf_counter() - t0, self.model)
        if self.provider == "openai":
            kw = dict(model=self.model, temperature=self.g["temperature"], max_tokens=mt,
                      messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
            if json_mode and schema is not None and self.g.get("structured_output"):
                kw["response_format"] = {"type": "json_schema",
                                         "json_schema": {"name": "answer", "schema": schema, "strict": True}}
            elif json_mode:
                kw["response_format"] = {"type": "json_object"}
            # Chat-template switches for open models served by vLLM (e.g. Qwen3 thinking mode).
            ctk = dict(self.g.get("chat_template_kwargs") or {})
            if self.g.get("enable_thinking") is not None:
                ctk["enable_thinking"] = bool(self.g["enable_thinking"])
            if ctk:
                kw["extra_body"] = {"chat_template_kwargs": ctk}
            resp = _retry(lambda: client.chat.completions.create(**kw), tries=self.g.get("retry_attempts", 4))
            u = resp.usage
            return LLMResult(resp.choices[0].message.content or "", getattr(u, "prompt_tokens", 0),
                             getattr(u, "completion_tokens", 0), time.perf_counter() - t0, self.model)
        raise ValueError(f"unknown provider {self.provider}")

    def cost(self, r: LLMResult) -> float | None:
        pi, po = self.g.get("price_input_per_mtok"), self.g.get("price_output_per_mtok")
        if pi is None or po is None:
            return None
        return (r.input_tokens * pi + r.output_tokens * po) / 1e6


def _retry(fn, tries: int = 4):
    for k in range(tries):
        try:
            return fn()
        except Exception as e:  # rate limits / transient errors
            name = type(e).__name__
            if k == tries - 1 or not any(s in name for s in ("RateLimit", "Timeout", "Connection", "InternalServer", "Overloaded")):
                raise
            time.sleep(2 ** k)


def parse_json(text: str) -> dict | None:
    """Extract the first JSON object from a model reply (tolerates code fences / preambles)."""
    if not isinstance(text, str):
        return None
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip()).strip()
    decoder = json.JSONDecoder()
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        pass
    # Accept a single object after a prose preamble, without hand-parsing escaped quotes.
    start = text.find("{")
    if start >= 0:
        try:
            data, end = decoder.raw_decode(text, start)
            if not text[end:].strip():
                return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            pass
    return None


# ---------------------------------------------------------------------------- mock
_SRC = re.compile(r"<source id=\"(S\d+)\"[^>]*>\n(.*?)\n</source>", re.S)


def mock_generate(system: str, user: str) -> str:
    """Deterministic extractive stand-in for tests and offline pipeline checks.

    Picks the sentences with the highest word overlap with the question and cites them.
    """
    if "STANDALONE QUESTION" in system:
        return user.rsplit("Follow-up:", 1)[-1].strip()
    if "SUPPORT JUDGE" in system:
        return json.dumps({"verdict": "supported"})
    q = re.search(r"QUESTION:\s*(.*?)\n", user)
    qtok = set(bm25_tokenize(q.group(1) if q else user))
    sources = _SRC.findall(user)
    if not sources:
        return json.dumps({"decision": "abstain", "claims": [], "clarifying_question": "",
                           "reason": "No policy text available."})
    scored = []
    for sid, body in sources:
        for s in split_sentences(body.replace("\n", " ")):
            ov = len(qtok & set(bm25_tokenize(s)))
            scored.append((ov, sid, s))
    scored.sort(key=lambda x: -x[0])
    if not scored or scored[0][0] < 2:
        return json.dumps({"decision": "abstain", "claims": [], "clarifying_question": "",
                           "reason": "The provided sources do not address the question."})
    claims = [{"text": s, "citations": [sid]} for ov, sid, s in scored[:2] if ov >= 2]
    return json.dumps({"decision": "answer", "claims": claims, "clarifying_question": "",
                       "exceptions": ""})
