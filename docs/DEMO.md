# Demo preparation

Run from the repository root with dependencies installed and indexes built, as
described in the README. The mock generator still needs retrieval assets; it is not
a replacement for building indexes or downloading retrieval models.

```bash
python3 scripts/build_index.py configs/systems/proposed.yaml configs/systems/b3_dense_rag.yaml
python3 scripts/ask.py "I'm on the faculty. Can I share my W&M password with a colleague?" --set generation.provider=mock
python3 app/chat_ui.py
```

Use your own API key in the environment and confirm the configured model before a
real demonstration. A mock run checks plumbing and must be labeled as a mock.

## Rehearsal sequence

1. Explain the frozen corpus and research question.
2. Ask the faculty password question; inspect the cited source and audience.
3. Try an ambiguous audience question such as “Can I share my password?” and record
   whether the system asks for clarification.
4. Ask a question outside corpus coverage and inspect abstention/contact behavior.
5. Compare the same answerable question under B3 and Proposed.
6. Show measured evaluation results and one confirmed failure case.

These are rehearsal probes, not guaranteed outcomes or benchmark labels. Check each
against actual outputs before presenting it. Keep a saved real output available if
network access fails; disclose when showing a recording or saved output.

## Before presenting

- Confirm the UI starts and citations open the intended sources.
- Keep API credentials out of screen sharing and repository files.
- Label the corpus date and avoid implying the demo gives current official advice.
- Record the final commit and configuration used for the demo.
