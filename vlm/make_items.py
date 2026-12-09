"""Build the VLM question items from the rendered cells. Reads only render manifests and layout geometry.

Usage: python vlm/make_items.py --renders renders --out data/items

Writes, for split in {study, dev} (study = the first 16 accepted layouts of each cell, dev = the rest):
  items-<split>.jsonl        main items (below)
  items-dup-<split>.jsonl    DUP control
  items-gap-<split>.jsonl    object-to-box distance (GAP) and same-input retest (RT)
  items-near-<split>.jsonl   camera-relative category (NEAR), resampled close/far (RS) and grey filler (FIL)
  items-near-<split>-pro.jsonl   NEAR with all four images only (the subset run on Gemini 3.1 Pro)

Main questions (exact answer key from the layout geometry):
  pos   close/far: target and grey box centres < ~30 cm apart (close) vs > ~45 cm apart (far); 30-45 cm is
        'ambiguous' and excluded from accuracy.
  dist  distance (cm) from the camera of a named image to the target centre.
  size  longest dimension of the target (cm).
Conditions: MV (images 1-4, camera 1 first), AUX (the three other images), MVL (camera 1 last; worlds b, a1.3, a3)
and REF (camera 1 alone; world b, which has the same camera-1 image as every world a).
Controls:
  DUP   the MV close/far item with a second copy of other view 1 in slot 1 (worlds b, a2, a3).
  GAP   distance between target and box centres, with the images of the dist item (worlds b, a3; MV and AUX).
  RT    exact copies of world-b MV pos/dist/size and world-a3 MV pos items, sent with seed 1.
  NEAR  is the target about as far from the named camera as the box, or much nearer (same thresholds as pos)?
        Worlds b and a3; MV and AUX.
  RS    world-a3 close/far items of MV, AUX, MVL and DUP sent again with seeds 2, 3, 4.
  FIL   the MV close/far item with a uniform grey image in slot 1 (world b seed 0; world a3 seeds 0, 2, 3, 4).
"""
from pathlib import Path
import argparse
import hashlib
import json
import math

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CELLS = [('classroom_desk_familiar', 'sweep-desk-abo'), ('classroom_desk_rock', 'sweep-desk-rock'),
         ('classroom_wall_familiar', 'sweep-wall-abo'), ('flat_familiar', 'sweep-flat-abo'),
         ('flat_rock', 'sweep-flat-rock')]
RATIOS = ['1.15', '1.3', '1.5', '2', '3']
MVL_WORLDS = {'b', 'a1.3', 'a3'}
N_LAYOUTS = 16
NEAR_M, FAR_M = .30, .45
NAMES = json.loads((ROOT/'configs/target_names.json').read_text())

SCENE = {4: 'These four images show the same static scene at the same moment, photographed from four different camera '
            'positions. Nothing moves between the images.',
         3: 'These three images show the same static scene at the same moment, photographed from three different camera '
            'positions. Nothing moves between the images.',
         1: 'This image shows a scene.'}
GAP_Q = ('Estimate the distance between the centre of the {n} and the centre of the grey storage box, in centimetres. '
         'Answer with one number only.')
NEAR_Q = ('Compared with the grey storage box, is the {n} about as far from the camera that took Image {k}, or much '
          'nearer to that camera?')
NEAR_OPTS = [('same', 'About as far: their distances from that camera differ by less than about 30 cm.'),
             ('nearer', 'Much nearer: the {n} is more than about 45 cm nearer to that camera than the box.')]
SEEDS_RS = (2, 3, 4)


def article(name):
    return ('an ' if name[0] in 'aeiou' else 'a ') + name


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def binary(q, opts, swap):
    if swap:
        opts = opts[::-1]
    return (f'{q}\nA. {opts[0][1]}\nB. {opts[1][1]}\nAnswer with the letter A or B only.',
            {'A': opts[0][0], 'B': opts[1][0]})


def geometry(lay):
    """Target centre (world b), box centre, and the four camera centres, all relative to camera 1 (the renderer
    shifts the scene by -C). Box placement as in render/blender_job.py."""
    P, C = np.array(lay['pivot']), np.array(lay['camera'])
    az = math.radians(lay['azimuth_deg']); lat = np.array([-math.sin(az), math.cos(az), 0.])
    side = lay['reference_side']
    if lay['background'] in ('desk', 'support'):
        box = P + side*.18*lat; box[2] = lay['desk_top_z'] + .055   # desk height at the box spot taken as at the target
    else:
        box = P + side*.18*lat + np.array([0., .2, -.05])
    eyes = [np.array(v['eye']) for v in lay['view_sets']['default']]
    return P - C, box - C, eyes


def accepted(ds):
    val = json.loads((ds/'r3-default/validation.json').read_text())
    return sorted((r for r in val['records'] if r['status'] == 'ok'), key=lambda r: r['group'])


def main_items(renders, split_wanted):
    out = []
    for cell, name_ in CELLS:
        ds = renders/name_
        for i, rec in enumerate(accepted(ds)):
            split = 'study' if i < N_LAYOUTS else 'dev'
            if split != split_wanted:
                continue
            g, asset, lay = rec['group'], rec['target_asset'], rec['layout']
            name = NAMES.get(asset) or NAMES['_rock']
            swap = lay['index'] % 2 == 1
            P0, B0, eyes = geometry(lay)
            assert abs(np.linalg.norm(P0) - lay['distance_m']) < 1e-4 and np.allclose(eyes[0], 0)
            for wid, r, d in [('b', 1., ds/'r3-default')] + [(f'a{x}', float(x), ds/f'r{x}-default') for x in RATIOS]:
                w = wid[0]
                seqs = {s['sequence_id']: s for s in json.loads((d/'sequences.json').read_text())['sequences']}
                imgs = [str(d/x) for x in seqs[f'{g}-{w}-high_parallax']['images']]
                assert imgs[0].endswith('v00.png') and len(imgs) == 4
                T = P0/r
                centre_gap = float(np.linalg.norm(T - B0))
                pos_truth = 'close' if centre_gap < NEAR_M else 'far' if centre_gap > FAR_M else 'ambiguous'
                dist_true = [float(np.linalg.norm(T - e)) for e in eyes]   # per view: camera 1, then the other three
                conds = ['MV', 'AUX'] + (['MVL'] if wid in MVL_WORLDS else []) + (['REF'] if wid == 'b' else [])
                for c in conds:
                    views = {'MV': [0, 1, 2, 3], 'MVL': [1, 2, 3, 0], 'AUX': [1, 2, 3], 'REF': [0]}[c]
                    use = [imgs[v] for v in views]
                    k_img = views.index(0) + 1 if 0 in views else 1      # image whose camera the distance refers to
                    k_view = 0 if 0 in views else views[0]
                    head = f'{SCENE[len(use)]}\nThe scene contains a grey fabric storage box and {article(name)}.\n\n'
                    qs = {
                        'pos': binary(f'Are the {name} and the grey storage box close together or far apart?',
                                      [('close', 'Close together: their centres are less than about 30 cm apart.'),
                                       ('far', 'Far apart: their centres are more than about 45 cm apart.')], swap),
                        'dist': (f'Estimate the distance from the camera that took Image {k_img} to the centre of the '
                                 f'{name}, in centimetres. Answer with one number only.', None),
                        'size': (f'Estimate the longest dimension of the {name}, in centimetres. Answer with one number '
                                 f'only.', None),
                    }
                    truth = {'pos': pos_truth, 'dist': 100*dist_true[k_view], 'size': 100*lay['size_b_m']/r}
                    for kind, (qtext, optmap) in qs.items():
                        out.append({'item_id': f'{g}|{wid}|{c}|{kind}', 'split': split, 'set': 'rendered',
                                    'cell': cell, 'group': g, 'asset': asset, 'name': name, 'world': w,
                                    'ratio': None if w == 'b' else r, 'condition': c, 'question': kind,
                                    'options': optmap, 'prompt': head + qtext, 'images': use,
                                    'image_sha256': [sha(p) for p in use], 'truth': truth[kind],
                                    'truth_centre_gap_m': centre_gap, 'truth_dist_view_m': dist_true[k_view]})
    return out


def dup_items(items):
    """DUP: slot 1 holds a second copy of other view 1 instead of camera 1's image; all else as the MV pos item."""
    out = []
    for x in items:
        if x['set'] != 'rendered' or x['condition'] != 'MV' or x['question'] != 'pos':
            continue
        if not (x['world'] == 'b' or (x['world'] == 'a' and x['ratio'] in (2.0, 3.0))):
            continue
        assert len(x['images']) == 4 and x['images'][0].endswith('-v00.png'), x['item_id']
        y = dict(x)
        y['item_id'] = x['item_id'].replace('|MV|pos', '|DUP|pos')
        y['condition'] = 'DUP'
        y['images'] = [x['images'][1]] + x['images'][1:]
        y['image_sha256'] = [x['image_sha256'][1]] + x['image_sha256'][1:]
        y['mv_item_id'] = x['item_id']
        out.append(y)
    return out


def gap_items(items):
    """GAP (object-to-box distance) and RT (seed-1 retest of identical input)."""
    out = []
    for x in items:
        if x['set'] != 'rendered':
            continue
        wid = x['item_id'].split('|')[1]
        if x['question'] == 'dist' and wid in ('b', 'a3') and x['condition'] in ('MV', 'AUX'):
            head, q = x['prompt'].rsplit('\n\n', 1)
            assert q.startswith('Estimate the distance from the camera that took Image'), x['item_id']
            y = dict(x)
            y.update(item_id=f"{x['group']}|{wid}|{x['condition']}|gap", question='gap', options=None,
                     prompt=head + '\n\n' + GAP_Q.format(n=x['name']), truth=100 * x['truth_centre_gap_m'],
                     seed=0, source_item_id=x['item_id'], amendment=8)
            out.append(y)
        if x['condition'] == 'MV' and ((wid == 'b' and x['question'] in ('pos', 'dist', 'size'))
                                       or (wid == 'a3' and x['question'] == 'pos')):
            y = dict(x)
            y.update(item_id=x['item_id'] + '|RT', seed=1, source_item_id=x['item_id'], amendment=8)
            out.append(y)
    return out


def near_items(items, dup, geo, grey):
    """NEAR (camera-relative category), RS (resampled close/far) and FIL (grey image in slot 1)."""
    grey_sha = sha(grey)
    base = {x['item_id']: x for x in items if x['set'] == 'rendered'}
    dup = {x['item_id']: x for x in dup}
    out = []
    for g in sorted({x['group'] for x in base.values()}):
        P0, B0, eyes = geo[g]
        for wid, r in (('b', 1.), ('a3', 3.)):
            for c in ('MV', 'AUX'):
                x = base[f'{g}|{wid}|{c}|dist']
                head, q = x['prompt'].rsplit('\n\n', 1)
                k = int(q.split('camera that took Image ')[1].split(' ')[0])
                k_view = 0 if c == 'MV' else 1
                e = eyes[k_view]
                d = float(np.linalg.norm(B0 - e) - np.linalg.norm(P0/r - e))
                truth = 'same' if abs(d) < .30 else 'nearer' if d > .45 else 'ambiguous'
                swap = base[f'{g}|b|MV|pos']['options']['A'] == 'far'   # same option order as the close/far item
                opts = [(t, s.format(n=x['name'])) for t, s in NEAR_OPTS]
                qtext, optmap = binary(NEAR_Q.format(n=x['name'], k=k), opts, swap)
                y = dict(x)
                y.update(item_id=f'{g}|{wid}|{c}|near', question='near', options=optmap, prompt=head + '\n\n' + qtext,
                         truth=truth, truth_near_diff_m=d, seed=0, source_item_id=x['item_id'], amendment=9)
                out.append(y)
        for src in (base[f'{g}|a3|MV|pos'], base[f'{g}|a3|AUX|pos'], base[f'{g}|a3|MVL|pos'], dup[f'{g}|a3|DUP|pos']):
            for s in SEEDS_RS:
                y = dict(src)
                y.update(item_id=f"{src['item_id']}|S{s}", seed=s, source_item_id=src['item_id'], amendment=9)
                out.append(y)
        for wid, seeds in (('b', (0,)), ('a3', (0,) + SEEDS_RS)):
            x = base[f'{g}|{wid}|MV|pos']
            for s in seeds:
                y = dict(x)
                y.update(item_id=f'{g}|{wid}|FIL|pos' + (f'|S{s}' if s else ''), condition='FIL',
                         images=[str(grey)] + x['images'][1:], image_sha256=[grey_sha] + x['image_sha256'][1:],
                         seed=s, source_item_id=x['item_id'], amendment=9)
                out.append(y)
    return out


def write(path, rows):
    path.write_text(''.join(json.dumps(x) + '\n' for x in rows))
    print(path.name, len(rows), 'items,', len({x['group'] for x in rows}), 'layouts')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--renders', type=Path, default=ROOT/'renders')
    ap.add_argument('--out', type=Path, default=ROOT/'data/items')
    a = ap.parse_args()
    renders, out = a.renders.resolve(), a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    grey = out/'filler-grey-518.png'
    if not grey.exists():
        Image.fromarray(np.full((518, 518, 3), 128, np.uint8)).save(grey)
    geo = {rec['group']: geometry(rec['layout']) for _, name_ in CELLS for rec in accepted(renders/name_)}
    for split in ('study', 'dev'):
        items = main_items(renders, split)
        dup = dup_items(items)
        near = near_items(items, dup, geo, grey)
        write(out/f'items-{split}.jsonl', items)
        write(out/f'items-dup-{split}.jsonl', dup)
        write(out/f'items-gap-{split}.jsonl', gap_items(items))
        write(out/f'items-near-{split}.jsonl', near)
        write(out/f'items-near-{split}-pro.jsonl', [y for y in near if y['question'] == 'near' and y['condition'] == 'MV'])


if __name__ == '__main__':
    main()
