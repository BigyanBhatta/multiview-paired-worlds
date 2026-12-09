"""Download the scanned objects used by the renderer into assets/.

Usage: python render/fetch_assets.py [--assets assets]

- ABO objects (CC BY 4.0): assets/abo/<id>.glb from the Amazon Berkeley Objects bucket.
- Poly Haven rocks (CC0): assets/polyhaven/<id>/<id>_1k.gltf with its buffers and textures.
The two Blender demo scenes are not downloaded here (see README): put them at the paths in configs/assets.json,
relative to --assets. The script reports whether they are present.
"""
from pathlib import Path
import argparse
import hashlib
import json
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
ASSETS = json.loads((ROOT/'configs/assets.json').read_text())
ABO_URL = 'https://amazon-berkeley-objects.s3.amazonaws.com/3dmodels/original/{last}/{id}.glb'
POLYHAVEN_API = 'https://api.polyhaven.com/files/{id}'
HEADERS = {'User-Agent': 'multiview-paired-worlds asset fetch'}


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=120) as r:
        return r.read()


def save(path, url):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    data = get(url)
    tmp = path.with_suffix(path.suffix + '.part'); tmp.write_bytes(data); tmp.replace(path)
    print('saved', path, len(data), 'bytes', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--assets', type=Path, default=ROOT/'assets')
    a = ap.parse_args()
    for oid in [ASSETS['reference_object']] + ASSETS['abo_objects']:
        save(a.assets/'abo'/f'{oid}.glb', ABO_URL.format(last=oid[-1], id=oid))
    for rid in ASSETS['rocks']:
        gltf = json.loads(get(POLYHAVEN_API.format(id=rid)))['gltf']['1k']['gltf']
        d = a.assets/'polyhaven'/rid
        save(d/f'{rid}_1k.gltf', gltf['url'])
        for rel, f in gltf.get('include', {}).items():
            save(d/rel, f['url'])
    for name, s in ASSETS['scenes'].items():
        p = a.assets/s['path']
        if not p.exists():
            print(f'MISSING scene {name}: put {s["source"]} at {p}')
        elif s.get('sha256') and hashlib.sha256(p.read_bytes()).hexdigest() != s['sha256']:
            print(f'WARNING scene {name}: {p} differs from the file used in the paper (sha256 mismatch)')
        else:
            print(f'scene {name}: ok')


if __name__ == '__main__':
    main()
