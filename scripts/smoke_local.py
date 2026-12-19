#!/usr/bin/env python3
"""Small live-model engineering check, not a scored or human-verified benchmark."""
import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from policyqa.config import load_config
from policyqa.pipeline import PolicyQA
from policyqa.presentation import public_answer
from policyqa.generation.prompts import prompt_hashes

parser = argparse.ArgumentParser()
parser.add_argument('--limit', type=int, default=3)
parser.add_argument('--out', default='reports/local_smoke.json')
args = parser.parse_args()

cfg = load_config('configs/local.yaml', ['generation.model=' + os.getenv('POLICYQA_MODEL', 'policyqa-local')])
qa = PolicyQA(cfg)
probes = [
    "I'm on the faculty. Can I share my W&M password with a colleague?",
    'What is the exact scholarship renewal deadline for next semester?',
    'Can I share my password?',
]
rows = []
for question in probes[:args.limit]:
    response = qa.answer(question)
    rows.append({'question': question, 'response': public_answer(response, qa.docs),
                 'usage': response.usage, 'timings': response.timings})
    print(json.dumps({'question': question, 'decision': response.decision,
                      'answer': response.answer, 'seconds': round(response.timings['total_s'], 1)}), flush=True)
out = Path(args.out)
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps({'kind': 'engineering smoke check; not benchmark results',
                           'created_at': datetime.now(timezone.utc).isoformat(),
                           'system': cfg['system']['name'], 'model': cfg['generation']['model'],
                           'config': cfg, 'prompt_hashes': prompt_hashes(),
                           'probes': rows}, indent=2))
print(f'Saved {out}', flush=True)
