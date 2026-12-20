"""End-to-end systems: B1 (BM25 chunks), B2 (closed-book LLM), B3 (basic dense RAG), Proposed.

Which system runs is decided entirely by the config (`system.type` + module switches), so
incremental additions and removal ablations are just config overrides.
"""
from __future__ import annotations

import time
from pathlib import Path

import yaml

from .config import config_hash, resolve
from .generation.llm import LLM, parse_json
from .generation.prompts import (ANSWER_SCHEMA, CLOSED_BOOK_SYSTEM, CONDENSE_SYSTEM, RAG_SYSTEM, REVISE_SCHEMA,
                                 REVISE_SYSTEM, closed_book_user, condense_user, rag_user, revise_user)
from .retrieval.index import CorpusIndex
from .retrieval.retriever import Retriever
from .retrieval.applicability import question_audience, doc_matches_audience
from .schema import Claim, Document, Response
from .support.verify import SupportChecker, best_source_sentence, validate_citations


class PolicyQA:
    def __init__(self, cfg: dict, index: CorpusIndex | None = None):
        self.cfg = cfg
        self.sys = cfg.get("system", {"name": "proposed", "type": "rag"})
        self.type = self.sys["type"]
        self.index = index if index is not None or self.type == "closed_book" else CorpusIndex(cfg)
        self.retriever = Retriever(self.index, cfg) if self.index is not None else None
        self.llm = LLM(cfg["generation"]) if self.type != "retrieval_only" else None
        self.support_on = cfg["support"]["enabled"] and self.type == "rag"
        self.checker = SupportChecker(cfg["support"], self.llm) if self.support_on else None
        office_file = resolve(cfg, cfg["support"]["office_directory"])
        self.offices = yaml.safe_load(Path(office_file).read_text()) if office_file.exists() else {}
        self.cfg_hash = config_hash(cfg)

    @property
    def docs(self) -> dict[str, Document]:
        return self.index.docs if self.index is not None else {}

    # ------------------------------------------------------------------ helpers
    def contact_for(self, doc: Document | None) -> dict[str, str]:
        fb = {"name": "W&M Policy Library", "url": self.cfg["support"]["fallback_contact_url"]}
        if doc is None:
            return fb
        for k, v in (self.offices or {}).items():
            if k.lower() in (doc.office or "").lower():
                return {"name": v.get("name", k), "url": v.get("url", ""), "contact": v.get("contact", ""),
                        "policy_url": doc.url}
        return {"name": doc.office or fb["name"], "url": doc.url, "policy_url": doc.url}

    def _usage(self, results, resp: Response) -> None:
        it = sum(r.input_tokens for r in results)
        ot = sum(r.output_tokens for r in results)
        costs = [self.llm.cost(r) for r in results] if self.llm else []
        resp.usage = {"input_tokens": it, "output_tokens": ot, "llm_calls": len(results),
                      "cost_usd": (sum(costs) if costs and all(c is not None for c in costs) else None),
                      "model": (results[0].model if results else (self.llm.model if self.llm else None)),
                      "config_hash": self.cfg_hash}

    def condense(self, history: list[tuple[str, str]], q: str, calls: list) -> str:
        if not history or not self.llm or not self.cfg["generation"].get("condense_followups", True):
            return q
        h = history[-self.cfg["generation"].get("history_turns", 3):]
        r = self.llm.complete(CONDENSE_SYSTEM, condense_user(h, q), json_mode=False, max_tokens=150)
        calls.append(r)
        return r.text.strip().strip('"') or q

    # ------------------------------------------------------------------ main
    def answer(self, question: str, history: list[tuple[str, str]] | None = None) -> Response:
        t_all = time.perf_counter()
        calls: list = []
        resp = Response(question=question, system=self.sys["name"], decision="", answer="")
        q = self.condense(history or [], question, calls)
        resp.standalone_question = q

        if self.type == "closed_book":
            r = self.llm.complete(CLOSED_BOOK_SYSTEM, closed_book_user(q), schema=ANSWER_SCHEMA)
            calls.append(r)
            resp.raw_generation = r.text
            self._apply_generation(resp, parse_json(r.text), passages=[])
            if resp.decision == "parse_error":
                return self._abstain(resp, "I couldn't produce a reliable answer.", None, calls, t_all)
            resp.timings = {"generate_s": r.latency_s}
            return self._finish(resp, calls, t_all)

        rr = self.retriever.retrieve(q)
        resp.passages = rr.passages
        resp.retrieved_ids = [p.chunk.chunk_id for p in rr.passages]
        resp.timings.update(rr.timings)
        resp.flags.extend(rr.applicability.flags)
        top_doc = self.docs[rr.passages[0].chunk.doc_id] if rr.passages else None

        if self.type == "retrieval_only":   # B1
            resp.decision = "retrieval_only"
            resp.answer = "\n\n".join(f"[{p.source_id}] {p.chunk.header}\n{p.chunk.text}" for p in rr.passages)
            return self._finish(resp, calls, t_all)

        if rr.applicability.clarify:
            resp.decision = "clarify"
            resp.clarifying_question = rr.applicability.clarify
            resp.answer = rr.applicability.clarify
            return self._finish(resp, calls, t_all)

        min_s = self.cfg["retrieval"]["reranker"].get("min_score")
        if not rr.passages or (min_s is not None and rr.best_rerank is not None and rr.best_rerank < min_s):
            resp.flags.append("low_retrieval_confidence")
            return self._abstain(resp, "I couldn't find a policy passage that addresses this question.",
                                 top_doc, calls, t_all)

        t0 = time.perf_counter()
        r = self.llm.complete(RAG_SYSTEM, rag_user(q, rr.passages, self.docs, rr.applicability.notes),
                              schema=ANSWER_SCHEMA)
        calls.append(r)
        resp.timings["generate_s"] = time.perf_counter() - t0
        resp.raw_generation = r.text
        self._apply_generation(resp, parse_json(r.text), rr.passages)
        if resp.decision == "parse_error":
            resp.flags.append("parse_error")
            return self._abstain(resp, "I couldn't produce a reliable answer.", top_doc, calls, t_all)

        if (resp.decision == "clarify" and
                self.cfg["generation"].get("excerpt_on_redundant_clarification", False)):
            self._recover_redundant_clarification(resp, q)

        if self.support_on and resp.decision == "answer":
            t1 = time.perf_counter()
            calls.extend(self.checker.check(resp.claims, rr.passages) or [])
            resp.timings["support_s"] = time.perf_counter() - t1
            if self.cfg["support"]["method"] != "none":
                if (self.cfg["support"].get("revise") or {}).get("enabled", False):
                    calls.extend(self._revise_unsupported(resp, q))
                self._enforce_support(resp, top_doc)
        elif resp.decision in ("abstain", "clarify") and not resp.contact:
            resp.contact = self.contact_for(None)

        if resp.decision in ("answer", "limited") and rr.applicability.notes:
            resp.answer += "\n\nNote: " + " ".join(rr.applicability.notes)
        return self._finish(resp, calls, t_all)

    # ------------------------------------------------------------------ steps
    def _recover_redundant_clarification(self, resp: Response, question: str) -> None:
        """Offer a literal excerpt if a small model asks for an already supplied audience.

        This is explicitly a limited source excerpt, not a synthesized policy judgment.
        No inferred metadata or model-written paraphrase is promoted to a verified fact.
        """
        audience = question_audience(question)
        if not audience or not question_audience(resp.clarifying_question):
            return
        tokens = set(self.index.lexical_tokens(question))
        candidates = []
        for p in resp.passages:
            doc = self.docs[p.chunk.doc_id]
            if doc_matches_audience(doc, audience) is not True or "all" in doc.audience:
                continue
            for line in p.chunk.text.splitlines():
                line = line.strip()
                overlap = len(tokens & set(self.index.lexical_tokens(line)))
                if overlap >= 2:
                    candidates.append((overlap, p, line))
        if not candidates:
            return
        _, passage, excerpt = max(candidates, key=lambda item: item[0])
        resp.decision = "limited"
        resp.clarifying_question = ""
        resp.flags.append("literal_excerpt_fallback")
        resp.claims = [Claim(text=excerpt, citations=[passage.source_id],
                             valid_citations=[passage.source_id], supported=True,
                             support_scores={"literal_source_match": 1.0}, section="explanation")]
        resp.contact = self.contact_for(self.docs[passage.chunk.doc_id])
        resp.answer = ("I found relevant policy text, but couldn't confidently interpret it. "
                       "Here is the exact excerpt from the policy for your audience:\n\n" +
                       self.render_claims(resp.claims))

    def _apply_generation(self, resp: Response, data: dict | None, passages) -> None:
        if not isinstance(data, dict):
            resp.decision = "parse_error"
            return
        dec = data.get("decision")
        raw_claims = data.get("claims", [])
        if dec not in ("answer", "clarify", "abstain") or not isinstance(raw_claims, list):
            resp.decision = "parse_error"
            return
        resp.decision = dec
        claims = []
        for c in raw_claims:
            if not isinstance(c, dict) or not isinstance(c.get("text"), str):
                resp.decision = "parse_error"
                return
            if c["text"].strip():
                cites = c.get("citations") or []
                cites = [cites] if isinstance(cites, str) else cites
                if not isinstance(cites, list) or any(not isinstance(x, str) for x in cites):
                    resp.decision = "parse_error"
                    return
                cites = [x.strip("[] ") for x in cites]
                section = c.get("section", "direct_answer")
                if section not in ("direct_answer", "explanation", "next_steps"):
                    section = "direct_answer"
                claims.append(Claim(text=c["text"].strip(), citations=cites, section=section))
        resp.claims = claims
        invalid = validate_citations(claims, passages)
        if invalid:
            resp.flags.append(f"invalid_citations:{','.join(sorted(set(invalid)))}")
        if resp.decision == "clarify":
            resp.claims = []
            resp.clarifying_question = str(data.get("clarifying_question") or "Are you asking as a student, faculty member, or staff member?")
            resp.answer = resp.clarifying_question
        elif resp.decision == "abstain":
            resp.claims = []
            resp.answer = "I couldn't verify an answer from the policy sources available to me."
        else:
            if not claims:
                resp.decision = "abstain"
                resp.answer = "I couldn't verify an answer from the policy sources available to me."
            else:
                resp.answer = self.render_claims(claims)

    @staticmethod
    def render_claims(claims: list[Claim]) -> str:
        parts = []
        for c in claims:
            cites = c.valid_citations
            parts.append(c.text + ("" if not cites else " " + "".join(f"[{i}]" for i in cites)))
        return " ".join(parts)

    def _revise_unsupported(self, resp: Response, question: str) -> list:
        """Repair before removal: unsupported claims are rewritten from their cited passages and
        re-checked; a supporting (non direct-answer) claim that still fails is replaced by the
        best-matching verbatim sentence of its cited passages (if one matches well enough). Anything left is removed later by
        _enforce_support, exactly as without this step."""
        by_id = {p.source_id: p for p in resp.passages}
        bad = [i for i, c in enumerate(resp.claims) if not c.supported and c.valid_citations]
        if not bad:
            return []
        calls = []
        rcfg = self.cfg["support"].get("revise") or {}
        flagged = [(i, resp.claims[i].text,
                    [(sid, f"{by_id[sid].chunk.header}\n{by_id[sid].chunk.text}") for sid in resp.claims[i].valid_citations])
                   for i in bad]
        r = self.llm.complete(REVISE_SYSTEM, revise_user(question, flagged), json_mode=True,
                              schema=REVISE_SCHEMA, max_tokens=rcfg.get("max_tokens", 600))
        calls.append(r)
        revs = {}
        for x in (parse_json(r.text) or {}).get("revisions") or []:
            if isinstance(x, dict) and isinstance(x.get("id"), int) and isinstance(x.get("text"), str):
                revs[x["id"]] = x["text"].strip()
        candidates = {i: Claim(text=revs[i], citations=list(resp.claims[i].valid_citations),
                               valid_citations=list(resp.claims[i].valid_citations), section=resp.claims[i].section)
                      for i in bad if revs.get(i)}
        if candidates:
            calls.extend(self.checker.check(list(candidates.values()), resp.passages) or [])
        n_rev = n_quote = 0
        for i in bad:
            old = resp.claims[i]
            new = candidates.get(i)
            if new is not None and new.supported:
                new.support_scores = {**new.support_scores, "revised": 1.0}
                resp.claims[i] = new
                n_rev += 1
                continue
            # A verbatim quote cannot stand in for the direct answer: it may be true but not
            # answer the question (dev: unanswerable questions turned into evasive answers).
            if rcfg.get("quote_fallback", True) and not old.contradicted and old.section != "direct_answer":
                sids = old.valid_citations
                hit = best_source_sentence(old.text, [by_id[sid].chunk.text for sid in sids])
                if hit is not None and hit[1] not in {c.text for c in resp.claims}:
                    ti, sent = hit
                    resp.claims[i] = Claim(text=sent, citations=[sids[ti]], valid_citations=[sids[ti]],
                                           supported=True, support_scores={"literal_source_match": 1.0},
                                           section=old.section)
                    n_quote += 1
        if n_rev:
            resp.flags.append(f"revised_claims:{n_rev}")
        if n_quote:
            resp.flags.append(f"quoted_claims:{n_quote}")
        if n_rev or n_quote:
            resp.answer = self.render_claims(resp.claims)
        return calls

    def _enforce_support(self, resp: Response, top_doc) -> None:
        claims = resp.claims
        supported = [c for c in claims if c.supported]
        if any(c.contradicted for c in claims):
            resp.flags.append("conflicting_evidence")
        frac = len(supported) / len(claims) if claims else 0.0
        resp.flags.append(f"supported_fraction:{frac:.2f}")
        cited_doc = None
        for c in claims:
            for sid in c.valid_citations:
                p = next((p for p in resp.passages if p.source_id == sid), None)
                if p:
                    cited_doc = self.docs[p.chunk.doc_id]
                    break
            if cited_doc:
                break
        contact = self.contact_for(cited_doc or top_doc)
        if frac >= self.cfg["support"]["min_supported_fraction"]:
            return
        resp.contact = contact
        if supported:
            resp.decision = "limited"
            resp.claims = supported
            resp.answer = (self.render_claims(supported) +
                           f"\n\nI could not verify the rest of the answer against the policy text. "
                           f"For anything else, please contact {contact['name']}: {contact['url']}")
        else:
            resp.decision = "abstain"
            resp.claims = []
            resp.answer = ("I couldn't find policy text that clearly supports an answer. "
                           f"Please contact {contact['name']}: {contact['url']}")

    def _abstain(self, resp: Response, msg: str, doc, calls, t_all) -> Response:
        resp.decision = "abstain"
        resp.contact = self.contact_for(None)
        resp.answer = f"{msg} Please contact {resp.contact['name']}: {resp.contact['url']}"
        return self._finish(resp, calls, t_all)

    def _finish(self, resp: Response, calls, t_all) -> Response:
        resp.timings["total_s"] = time.perf_counter() - t_all
        self._usage(calls, resp)
        return resp
