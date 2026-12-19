#!/usr/bin/env python
"""PolicyQA chat UI (Gradio).

    python app/chat_ui.py                      # Proposed system
    python app/chat_ui.py --set generation.provider=mock   # offline demo
Shows cited policy titles, sections/pages, links and dates; keeps a short session for
follow-ups (rewritten into standalone questions). It cannot decide individual exceptions.
"""
import argparse
import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gradio as gr  # noqa: E402

from policyqa.config import load_config  # noqa: E402
from policyqa.pipeline import PolicyQA  # noqa: E402
from policyqa.schema import Response  # noqa: E402

DISCLAIMER = ("PolicyQA answers from the public W&M Policy Library and cites the sections it used. "
              "It is not an official determination and cannot approve exceptions for your situation - "
              "contact the responsible office for that.")

BADGE = {"answer": "✅ Answer", "limited": "⚠️ Partial answer", "clarify": "❓ Need a detail",
         "abstain": "🚫 Not enough evidence", "retrieval_only": "📄 Passages"}


def render_sources(resp: Response, docs) -> str:
    cited = {s for c in resp.claims for s in (c.valid_citations or [])}
    shown = [p for p in resp.passages if p.source_id in cited] or (
        resp.passages[:3] if resp.decision in ("abstain", "clarify") else [])
    if not shown and not resp.contact:
        return ""
    out = ["### Sources" if cited else "### Closest passages"]
    for p in shown:
        d = docs[p.chunk.doc_id]
        dates = []
        if d.effective_date_raw:
            dates.append(f"effective {d.effective_date_raw}")
        if d.last_updated_raw:
            dates.append(f"updated {d.last_updated_raw}")
        if d.last_reviewed_raw:
            dates.append(f"reviewed {d.last_reviewed_raw}")
        pages = f" · p. {', '.join(map(str, p.chunk.pages))}" if p.chunk.pages else ""
        section = " > ".join(p.chunk.header.split(" > ")[1:]) or ", ".join(p.chunk.section_keys[:2])
        out.append(f"**[{p.source_id}] [{html.escape(d.title)}]({d.url})** — {html.escape(section)}{pages}  \n"
                   f"<small>{'; '.join(dates) or 'dates not stated'} · office: {html.escape(d.office or 'n/a')}</small>")
        snippet = p.chunk.text[:500] + ("…" if len(p.chunk.text) > 500 else "")
        out.append(f"<details><summary>show text</summary>\n\n{html.escape(snippet)}\n\n</details>")
    if resp.contact:
        c = resp.contact
        out.append(f"**Contact:** [{html.escape(c.get('name', ''))}]({c.get('url', '')}) {html.escape(c.get('contact', ''))}")
    return "\n\n".join(out)


def build(cfg: dict) -> gr.Blocks:
    qa = PolicyQA(cfg)

    def respond(message: str, chat: list, history_pairs: list):
        if not message.strip():
            return chat, history_pairs, gr.update()
        resp = qa.answer(message, history=history_pairs[-cfg["generation"].get("history_turns", 3):])
        badge = BADGE.get(resp.decision, resp.decision)
        body = f"**{badge}**\n\n{resp.answer}"
        if resp.standalone_question and resp.standalone_question != message:
            body += f"\n\n<small>Interpreted as: “{html.escape(resp.standalone_question)}”</small>"
        chat = chat + [{"role": "user", "content": message}, {"role": "assistant", "content": body}]
        history_pairs = history_pairs + [(message, resp.answer)]
        return chat, history_pairs, render_sources(resp, qa.docs)

    with gr.Blocks(title="PolicyQA – W&M policies") as demo:
        gr.Markdown(f"# PolicyQA\n{DISCLAIMER}")
        with gr.Row():
            with gr.Column(scale=3):
                chat = gr.Chatbot(height=520, label="Conversation")
                box = gr.Textbox(placeholder="e.g. Can I share my W&M password with a coworker?", label="Your question")
                with gr.Row():
                    send = gr.Button("Ask", variant="primary")
                    clear = gr.Button("New session")
                gr.Examples(["Is smoking allowed near building entrances?",
                             "I'm a faculty member. Can I share my password with my department admin?",
                             "Can I use my university email for political campaigning?",
                             "What is the parking fine for a missing permit?"], inputs=box)
            with gr.Column(scale=2):
                sources = gr.Markdown()
        state = gr.State([])
        send.click(respond, [box, chat, state], [chat, state, sources]).then(lambda: "", None, box)
        box.submit(respond, [box, chat, state], [chat, state, sources]).then(lambda: "", None, box)
        clear.click(lambda: ([], [], ""), None, [chat, state, sources])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    build(load_config(a.config, a.set)).launch(server_port=a.port, share=a.share)
