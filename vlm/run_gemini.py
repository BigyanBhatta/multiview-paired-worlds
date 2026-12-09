"""Run items on a Gemini model through Vertex AI (application-default credentials).

Usage: python vlm/run_gemini.py --items data/items/items-study.jsonl --model gemini-3.8-flash \
           --out data/responses/gemini-3.8-flash.jsonl --project YOUR_GCP_PROJECT [--limit N] [--workers 8]

Resumable: items whose item_id is already in --out with status ok are skipped. Each request is one user turn with an
"Image k:" text part before image k, then the prompt. Provider-default sampling (including thinking); structured output
(a letter A/B or a number); the seed is read from the item (default 0).
"""
import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from google import genai
from google.genai import types

BIN = {'type': 'OBJECT', 'properties': {'answer': {'type': 'STRING', 'enum': ['A', 'B']}}, 'required': ['answer']}
NUM = {'type': 'OBJECT', 'properties': {'value': {'type': 'NUMBER'}}, 'required': ['value']}  # neutral key
NUMERIC = {'size', 'dist', 'gap'}


def build(item):
    parts = []
    for i, p in enumerate(item['images']):
        parts.append(types.Part.from_text(text=f'Image {i + 1}:'))
        parts.append(types.Part.from_bytes(data=Path(p).read_bytes(), mime_type='image/png'))
    parts.append(types.Part.from_text(text=item['prompt']))
    return parts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--items', required=True); ap.add_argument('--model', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=8); ap.add_argument('--filter', default='')
    ap.add_argument('--project', required=True, help='Google Cloud project with Vertex AI enabled')
    ap.add_argument('--location', default='global')
    a = ap.parse_args()
    items = [json.loads(l) for l in open(a.items)]
    if a.filter:
        items = [x for x in items if a.filter in x['item_id']]
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {r['item_id'] for r in map(json.loads, open(out)) if r.get('status') == 'ok'}
    todo = [x for x in items if x['item_id'] not in done]
    if a.limit:
        todo = todo[:a.limit]
    import google.auth
    creds, _ = google.auth.default(scopes=['https://www.googleapis.com/auth/cloud-platform'])
    client = genai.Client(vertexai=True, project=a.project, location=a.location, credentials=creds.with_quota_project(a.project))
    lock = threading.Lock(); f = open(out, 'a')
    tot = {'in': 0, 'out': 0, 'think': 0, 'ok': 0, 'err': 0}

    def one(item):
        schema = NUM if item['question'] in NUMERIC else BIN
        assert (item['options'] is None) == (schema is NUM), item['item_id']
        cfg = types.GenerateContentConfig(response_mime_type='application/json', response_schema=schema, seed=item.get('seed', 0))
        rec = {'item_id': item['item_id'], 'model': a.model, 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
        for attempt in range(6):
            try:
                r = client.models.generate_content(model=a.model, contents=build(item), config=cfg)
                u = r.usage_metadata
                rec.update(status='ok', text=r.text, usage={'in': u.prompt_token_count or 0,
                           'out': u.candidates_token_count or 0, 'think': u.thoughts_token_count or 0},
                           finish=str(r.candidates[0].finish_reason) if r.candidates else None,
                           model_version=getattr(r, 'model_version', None))
                break
            except Exception as e:  # noqa: BLE001
                rec.update(status='error', error=f'{type(e).__name__}: {str(e)[:300]}')
                msg = str(e)
                if not any(c in msg for c in ('429', '500', '503', '504', 'RESOURCE_EXHAUSTED', 'UNAVAILABLE', 'DEADLINE')):
                    break
                time.sleep(min(60, 4 * 2 ** attempt))
        with lock:
            f.write(json.dumps(rec) + '\n'); f.flush()
            if rec['status'] == 'ok':
                tot['ok'] += 1
                for k in ('in', 'out', 'think'):
                    tot[k] += rec['usage'][k]
            else:
                tot['err'] += 1
            n = tot['ok'] + tot['err']
            if n % 100 == 0:
                print(n, '/', len(todo), tot, flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))
    print('DONE', a.model, len(todo), tot, flush=True)


if __name__ == '__main__':
    main()
