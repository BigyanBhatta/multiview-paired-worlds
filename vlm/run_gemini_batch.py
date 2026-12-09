"""Vertex AI batch prediction for items the online runner (run_gemini.py) did not get answered.

Same images, prompts, output schemas and seeds as run_gemini.py: each request is one user turn with "Image k:" text
parts, image k (a gs:// reference to the identical PNG bytes) and the prompt. Only the serving path differs.

  python vlm/run_gemini_batch.py prepare --model gemini-3.1-pro-preview --tag pro1 --items data/items/items-study.jsonl \
      --online data/responses/gemini-3.1-pro-preview.jsonl --project P --bucket B   # unanswered items -> gs://B/<tag>/in.jsonl
  python vlm/run_gemini_batch.py submit  --model gemini-3.1-pro-preview --tag pro1 --project P --bucket B
  python vlm/run_gemini_batch.py state   --tag pro1 --project P --bucket B
  python vlm/run_gemini_batch.py collect --tag pro1 --project P --bucket B
      # -> --batch-out (default data/responses/<model>-batch.jsonl)

When scoring, pass the batch file before the online file: an item answered online keeps its online answer.
"""
import argparse
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import google.auth
from google.auth.transport.requests import AuthorizedSession

ROOT = Path(__file__).resolve().parents[1]
BIN = {'type': 'OBJECT', 'properties': {'answer': {'type': 'STRING', 'enum': ['A', 'B']}}, 'required': ['answer']}
NUM = {'type': 'OBJECT', 'properties': {'value': {'type': 'NUMBER'}}, 'required': ['value']}
NUMERIC = {'size', 'dist', 'gap'}
P = BUCKET = None          # set from --project / --bucket
BD = ROOT/'data/batch'     # set from --work
_local = threading.local()


def sess():
    if not hasattr(_local, 's'):
        creds, _ = google.auth.default(scopes=['https://www.googleapis.com/auth/cloud-platform'])
        _local.s = AuthorizedSession(creds.with_quota_project(P))
    return _local.s


def uri(sha):
    return f'gs://{BUCKET}/img/{sha}.png'


def request(item):
    parts = []
    for i, sha in enumerate(item['image_sha256']):
        parts.append({'text': f'Image {i + 1}:'})
        parts.append({'fileData': {'fileUri': uri(sha), 'mimeType': 'image/png'}})
    parts.append({'text': item['prompt']})
    schema = NUM if item['question'] in NUMERIC else BIN
    assert (item['options'] is None) == (schema is NUM), item['item_id']
    return {'contents': [{'role': 'user', 'parts': parts}],
            'generationConfig': {'responseMimeType': 'application/json', 'responseSchema': schema, 'seed': item.get('seed', 0)}}


def key_of(req, with_seed=True):
    parts = req['contents'][0]['parts']
    # the batch output echoes every part with null placeholders (e.g. "fileData": null on text parts)
    key = [parts[-1]['text']] + [p['fileData']['fileUri'] for p in parts if p.get('fileData')]
    if with_seed:   # resampled items differ only in the seed, which the output echoes in generationConfig
        key.append((req.get('generationConfig') or {}).get('seed', 0))
    return json.dumps(key)


def upload(path, name, ctype):
    for attempt in range(5):
        r = sess().post(f'https://storage.googleapis.com/upload/storage/v1/b/{BUCKET}/o?uploadType=media&name={name}',
                        data=Path(path).read_bytes() if isinstance(path, (str, Path)) else path,
                        headers={'Content-Type': ctype})
        if r.status_code == 200:
            return
        time.sleep(2 ** attempt)
    raise RuntimeError(f'upload {name}: {r.status_code} {r.text[:200]}')


def prepare(a):
    order = [json.loads(l) for l in open(a.items)]
    if a.first:
        order = order[:a.first]
    online = Path(a.online) if a.online else None
    ok = {r['item_id'] for r in map(json.loads, open(online)) if r.get('status') == 'ok'} if online and online.exists() else set()
    todo = [o for o in order if o['item_id'] not in ok]
    imgs = {}
    for o in todo:
        for p, h in zip(o['images'], o['image_sha256']):
            imgs[h] = p
    BD.mkdir(parents=True, exist_ok=True)
    man = BD/'uploaded-images.txt'
    have = set(man.read_text().split()) if man.exists() else set()
    need = [(h, p) for h, p in imgs.items() if h not in have]
    print(f'{a.model}: {len(todo)} items, {len(imgs)} images, {len(need)} to upload', flush=True)
    lock = threading.Lock()

    def up(hp):
        h, p = hp
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == h, p  # same bytes the online runner sends
        upload(p, f'img/{h}.png', 'image/png')
        with lock, open(man, 'a') as f:
            f.write(h + '\n')
    with ThreadPoolExecutor(16) as ex:
        for i, _ in enumerate(ex.map(up, need)):
            if (i + 1) % 250 == 0:
                print('uploaded', i + 1, flush=True)
    lines, kmap = [], {}
    for o in todo:
        req = request(o)
        k = key_of(req)
        assert k not in kmap, o['item_id']
        kmap[k] = o['item_id']
        lines.append(json.dumps({'request': req}))
    (BD/f'{a.tag}-in.jsonl').write_text('\n'.join(lines) + '\n')
    (BD/f'{a.tag}-map.json').write_text(json.dumps({'model': a.model, 'items': kmap, 'out': a.batch_out}))
    upload(('\n'.join(lines) + '\n').encode(), f'{a.tag}/in.jsonl', 'application/jsonl')
    print('prepared', a.tag, len(lines), 'requests', flush=True)


def host(loc):
    return 'aiplatform.googleapis.com' if loc == 'global' else f'{loc}-aiplatform.googleapis.com'


def submit(a):
    body = {'displayName': f'mvpw-{a.tag}', 'model': f'publishers/google/models/{a.model}',
            'inputConfig': {'instancesFormat': 'jsonl', 'gcsSource': {'uris': [f'gs://{BUCKET}/{a.tag}/in.jsonl']}},
            'outputConfig': {'predictionsFormat': 'jsonl', 'gcsDestination': {'outputUriPrefix': f'gs://{BUCKET}/{a.tag}/out/'}}}
    r = sess().post(f'https://{host(a.location)}/v1/projects/{P}/locations/{a.location}/batchPredictionJobs', json=body)
    j = r.json()
    print(r.status_code, j.get('name'), j.get('state'), (j.get('error') or {}).get('message', ''))
    if r.status_code == 200:
        (BD/f'{a.tag}-job.json').write_text(json.dumps({'name': j['name'], 'location': a.location, 'model': a.model,
                                                        'submitted': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}))


def job(tag):
    j = json.loads((BD/f'{tag}-job.json').read_text())
    return j, sess().get(f'https://{host(j["location"])}/v1/{j["name"]}').json()


def state(a):
    j, s = job(a.tag)
    print(a.tag, s.get('state'), s.get('completionStats'), (s.get('error') or {}).get('message', '')[:300],
          s.get('outputInfo', {}).get('gcsOutputDirectory', ''))


def collect(a):
    j, s = job(a.tag)
    outdir = s.get('outputInfo', {}).get('gcsOutputDirectory', '')
    print(a.tag, s.get('state'), s.get('completionStats'), outdir)
    if not outdir:
        return
    prefix = outdir.replace(f'gs://{BUCKET}/', '').rstrip('/') + '/'
    names = [o['name'] for o in sess().get(f'https://storage.googleapis.com/storage/v1/b/{BUCKET}/o',
                                           params={'prefix': prefix}).json().get('items', []) if o['name'].endswith('.jsonl')]
    kmap = json.loads((BD/f'{a.tag}-map.json').read_text())
    model, out_name, kmap = kmap['model'], kmap.get('out'), kmap['items']
    recs, seen = [], set()
    for n in names:
        txt = sess().get(f'https://storage.googleapis.com/storage/v1/b/{BUCKET}/o/{n.replace("/", "%2F")}',
                         params={'alt': 'media'}).text
        (BD/f'{a.tag}-out-{Path(n).name}').write_text(txt)
        for line in txt.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            iid = kmap.get(key_of(row['request'])) or kmap.get(key_of(row['request'], with_seed=False))
            if iid is None or iid in seen:
                continue
            seen.add(iid)
            rec = {'item_id': iid, 'model': model, 'time': row.get('processed_time') or row.get('processedTime'),
                   'via': 'vertex-batch', 'job': j['name']}
            resp = row.get('response') or {}
            cands = resp.get('candidates') or []
            text = ''.join(p.get('text', '') for p in (cands[0].get('content', {}).get('parts', []) if cands else [])
                           if not p.get('thought'))
            if row.get('status') or not text:
                rec.update(status='error', error=str(row.get('status') or 'empty response')[:300])
            else:
                u = resp.get('usageMetadata', {})
                rec.update(status='ok', text=text, usage={'in': u.get('promptTokenCount', 0), 'out': u.get('candidatesTokenCount', 0),
                           'think': u.get('thoughtsTokenCount', 0)}, finish=cands[0].get('finishReason'),
                           model_version=resp.get('modelVersion'))
            recs.append(rec)
    out = Path(out_name) if out_name else ROOT/'data/responses'/f'{model}-batch.jsonl'
    out.parent.mkdir(parents=True, exist_ok=True)
    old = [json.loads(l) for l in open(out)] if out.exists() else []
    keep = {r['item_id']: r for r in old}
    for r in recs:  # first ok answer per item wins; an ok replaces an error
        cur = keep.get(r['item_id'])
        if cur is None or (cur.get('status') != 'ok' and r['status'] == 'ok'):
            keep[r['item_id']] = r
    out.write_text(''.join(json.dumps(r) + '\n' for r in keep.values()))
    print('collected', len(recs), 'ok', sum(r['status'] == 'ok' for r in recs), '->', out)


def main():
    global P, BUCKET, BD
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['prepare', 'submit', 'state', 'collect'])
    ap.add_argument('--model', default=''); ap.add_argument('--tag', required=True)
    ap.add_argument('--project', required=True); ap.add_argument('--bucket', required=True)
    ap.add_argument('--work', type=Path, default=ROOT/'data/batch', help='local directory for batch inputs and maps')
    ap.add_argument('--items', default=''); ap.add_argument('--first', type=int, default=0)
    ap.add_argument('--location', default='global')
    ap.add_argument('--online', default='', help='online responses file; items answered there are skipped')
    ap.add_argument('--batch-out', default='', help='batch answers file (default data/responses/<model>-batch.jsonl)')
    a = ap.parse_args()
    P, BUCKET, BD = a.project, a.bucket, a.work
    if a.cmd == 'prepare' and not a.items:
        ap.error('prepare needs --items')
    {'prepare': prepare, 'submit': submit, 'state': state, 'collect': collect}[a.cmd](a)


if __name__ == '__main__':
    main()
