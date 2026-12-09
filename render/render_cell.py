"""Render one cell of paired worlds (one scene, one support, one target type) at every conflict size.

Usage: python render/render_cell.py --scene classroom|flat --background desk|wall|support --target abo|rock \
           --first 300 --count 20 --output renders/sweep-desk-abo [--orbit-sets default narrow wide] \
           [--samples 128] [--threads 6] [--assets assets] [--blender blender]

Each layout is one Blender job (render/blender_job.py). OUTPUT gets one dataset per condition: r<r>-default for every
conflict size r, and r2-<set> for every other orbit set. In each dataset, world 'a' is the target at 1/r of its world-b
depth and world 'b' is the full-size target; the camera-1 image is one shared render, so it is bit-identical in both
worlds. A layout enters every dataset or none. Checks per world a<r> against b: object-id maps identical in camera 1;
background depth identical; target depth ratio b/a = r within 1e-4; target and reference object visible in every
used view; the other views differ.

Dataset format: rgb/<group>-<world>-v{00,04,05,06}.png (v00 is camera 1), evaluation/<group>-<world>-<view>.npz
(camera-z depth and object ids), sequences.json (duplicate_reference = camera 1 four times, high_parallax = all four
cameras), validation.json (per-layout checks and layout geometry).
"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ASSETS = json.loads((ROOT/'configs/assets.json').read_text())
POOL_ABO = ASSETS['abo_objects']   # sorted; layout i uses POOL[i % len(POOL)]
POOL_ROCK = ASSETS['rocks']
REFERENCE = ASSETS['reference_object']   # the grey fabric storage box
VIEWS = ['v00', 'v04', 'v05', 'v06']
# Italian Flat: Standard view transform with every light and emitter scaled by 2.17 (the scene's own +1.116-stop
# exposure), and the target placed on named furniture tops.
FLAT_JOB = {'colour': {'light_scale': 2.17},
            'support_objects': ['Kitchen', 'Kitchen.002', 'Kitchen.005', 'Kitchen.009', 'Kitchen.012', 'Table Kitchen', 'Table']}


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def wname(r):
    return f'a{r:g}'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scene', choices=['classroom', 'flat'], default='classroom')
    ap.add_argument('--background', choices=['desk', 'wall', 'support'], required=True)
    ap.add_argument('--target', choices=['abo', 'rock'], required=True)
    ap.add_argument('--first', type=int, required=True); ap.add_argument('--count', type=int, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--ratios', type=float, nargs='+', default=[1.15, 1.3, 1.5, 2., 3.])
    ap.add_argument('--orbit-sets', nargs='+', default=['default', 'narrow', 'wide'])
    ap.add_argument('--samples', type=int, default=128); ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--assets', type=Path, default=ROOT/'assets'); ap.add_argument('--blender', default='blender')
    args = ap.parse_args()
    if (args.scene == 'flat') != (args.background == 'support'):
        ap.error('use --background support with --scene flat, and desk or wall with --scene classroom')
    assets = args.assets.resolve()
    scene_file = assets/ASSETS['scenes'][args.scene]['path']
    out = args.output.resolve(); (out/'work').mkdir(parents=True, exist_ok=False)
    conds = [(r, 'default') for r in args.ratios] + [(2., s) for s in args.orbit_sets if s != 'default']
    cname = lambda r, s: f'r{r:g}-{s}'
    for r, s in conds:
        (out/cname(r, s)/'rgb').mkdir(parents=True); (out/cname(r, s)/'evaluation').mkdir()
    sequences = {c: [] for c in conds}; records = []
    for idx in range(args.first, args.first + args.count):
        group = f'sweep-{args.background}-{args.target}-{idx:03d}' if args.scene == 'classroom' else f'sweep-{args.scene}-{args.background}-{args.target}-{idx:03d}'
        work = out/'work'/group
        tg = POOL_ABO[idx % len(POOL_ABO)] if args.target == 'abo' else POOL_ROCK[idx % len(POOL_ROCK)]
        glb = str(assets/f'abo/{tg}.glb') if args.target == 'abo' else str(assets/f'polyhaven/{tg}/{tg}_1k.gltf')
        job = {'index': idx, 'background': args.background, 'target': args.target, 'target_glb': glb,
               'reference_glb': str(assets/f'abo/{REFERENCE}.glb'),
               'out_dir': str(work), 'samples': args.samples, 'bake_samples': args.samples, 'threads': args.threads,
               'resolution': 518, 'focal_fraction': 1.2, 'ratios': args.ratios, 'orbit_sets': args.orbit_sets,
               **(FLAT_JOB if args.scene == 'flat' else {})}
        work.mkdir(parents=True); (work/'job.json').write_text(json.dumps(job, indent=1))
        for attempt in range(3):  # Blender occasionally segfaults while building the BVH; retry the identical job
            log = work/f'blender-attempt-{attempt + 1}.log'
            with open(log, 'w') as fh:
                rc = subprocess.run([args.blender, '--background', '--factory-startup', '--disable-autoexec', str(scene_file), '--python',
                                     str(ROOT/'render/blender_job.py'), '--', str(work/'job.json')],
                                    stdout=fh, stderr=subprocess.STDOUT).returncode
            if rc == 0 and 'REALISM JOB DONE' in log.read_text():
                break
            print(group, f'render attempt {attempt + 1} failed (rc {rc}); retrying', flush=True)
        shutil.copyfile(log, work/'blender.log')
        if rc != 0 or 'REALISM JOB DONE' not in log.read_text():
            records.append({'group': group, 'status': 'render_failed', 'rc': rc}); print(group, 'RENDER FAILED', flush=True); continue
        tr = lambda name: np.load(work/f'truth-{name}.npz')
        rgb = lambda name: np.asarray(Image.open(work/f'rgb-{name}.png').convert('RGB'))
        tb = tr('b-v0'); checks = {}
        for r, s in conds:
            w = wname(r); ta = tr(f'{w}-v0'); m = ta['object_id'] == 1
            names = [(x, f'{x}-v0' if k == 0 else f'{x}-{s}-v{k}') for x in (w, 'b') for k in range(4)]
            checks[cname(r, s)] = {
                'ids_equal': bool(np.array_equal(ta['object_id'], tb['object_id'])),
                'background_depth_equal': bool(np.array_equal(ta['depth_camera_z'][~m], tb['depth_camera_z'][~m])),
                'target_depth_ratio_max_dev': float(np.abs(tb['depth_camera_z'][m]/ta['depth_camera_z'][m] - r).max()) if m.any() else None,
                'visible': all((tr(n)['object_id'] == 1).sum() >= 400 and (tr(n)['object_id'] == 2).sum() >= 200 for _, n in names),
                'aux_differ': all((rgb(f'{w}-{s}-v{k}') != rgb(f'b-{s}-v{k}')).any() for k in (1, 2, 3))}
        ok = all(c['ids_equal'] and c['background_depth_equal'] and c['target_depth_ratio_max_dev'] is not None
                 and c['target_depth_ratio_max_dev'] < 1e-4 and c['visible'] and c['aux_differ'] for c in checks.values())
        layout = json.loads((work/'layout.json').read_text())
        records.append({'group': group, 'status': 'ok' if ok else 'excluded', 'checks': checks, 'target_asset': tg, 'layout': layout})
        print(group, 'OK' if ok else 'EXCLUDED', json.dumps(checks), flush=True)
        if not ok:
            continue
        for r, s in conds:
            d = out/cname(r, s); names = {}
            (d/'work'/group).mkdir(parents=True); shutil.copyfile(work/'job.json', d/'work'/group/'job.json')  # camera for the readouts
            for x, w in (('a', wname(r)), ('b', 'b')):
                for k, v in enumerate(VIEWS):
                    rel = f'rgb/{group}-{x}-{v}.png'
                    shutil.copyfile(work/('rgb-ref.png' if k == 0 else f'rgb-{w}-{s}-v{k}.png'), d/rel); names[(x, v)] = rel
                    shutil.copyfile(work/(f'truth-{w}-v0.npz' if k == 0 else f'truth-{w}-{s}-v{k}.npz'), d/'evaluation'/f'{group}-{x}-{v}.npz')
                for cond, vs in (('duplicate_reference', ['v00']*4), ('high_parallax', VIEWS)):
                    imgs = [names[(x, v)] for v in vs]
                    sequences[(r, s)].append({'sequence_id': f'{group}-{x}-{cond}', 'assembly_group': group, 'split': 'development',
                                              'images': imgs, 'image_sha256': [sha256(d/i) for i in imgs], 'reference_index': 0})
    for r, s in conds:
        d = out/cname(r, s)
        (d/'sequences.json').write_text(json.dumps({'schema_version': 1, 'track': 'R',
            'notice': f'Paired worlds (conflict r = {r:g}, orbit {s}); Blender demo scene; ABO CC BY 4.0; '
                      'Poly Haven CC0. Pass only images to inference.', 'sequences': sequences[(r, s)]}, indent=1) + '\n')
        (d/'validation.json').write_text(json.dumps({'renderer': 'render/blender_job.py', 'scene': args.scene,
            'scene_sha256': sha256(scene_file), 'ratio': r, 'orbit_set': s,
            'records': [{**x, 'checks': x.get('checks', {}).get(cname(r, s))} for x in records]}, indent=1, default=float) + '\n')
    print('CELL DONE', out, sum(x['status'] == 'ok' for x in records), 'of', len(records))


if __name__ == '__main__':
    main()
