"""Score reconstruction runs: how much of the conflict each system follows, per layout and conflict size.

Usage: python recon/score.py outputs/recon/classroom/*.json --output outputs/recon-classroom.json
       python recon/score.py outputs/recon/flat/*.json --output outputs/recon-flat.json \
           --classroom-score outputs/recon-classroom.json

Score one scene per call (Classroom cells: sweep-desk-abo, sweep-desk-rock, sweep-wall-abo; Italian Flat cells:
sweep-flat-abo, sweep-flat-rock; the cell is the name of the directory holding the r<r>-default datasets).

Gain per layout (1 = follows the true change, 0 = unchanged): log(p_b / p_a) / log(t_b / t_a), where p is the median
predicted camera-1 depth on the target mask over the median on the box mask (truth masks, finite positive
predictions) and t the same on the truth depth. Fast3R: median over seeds 0-4. Layouts: the first 16 accepted per cell.
Validity per system, cell and r: |median duplicate_reference gain| <= 0.05 and >= 13 layouts with a gain.
Tests (one-sided sign tests pooled over cells): H1 for VGGT and MapAnything, mean gain at r = 1.15 and 1.3 minus gain
at r = 3 > 0 (Holm); H1c, pi3's median fall within +-0.15 (one-sided 95 % order-statistic bounds).
With --classroom-score: R2, Spearman between each system's tolerance (mean over r of the median over cells of the
cell medians) in Classroom and in this scene, exact permutation over 8!; Holm over the two H1 tests and R2.
"""
from pathlib import Path
import argparse
import collections
import hashlib
import itertools
import json
import math
import statistics

import numpy as np

CELLS = {'sweep-desk-rock': 'classroom_desk_rock', 'sweep-desk-abo': 'classroom_desk_familiar',
         'sweep-wall-abo': 'classroom_wall_familiar', 'sweep-flat-rock': 'flat_support_rock',
         'sweep-flat-abo': 'flat_support_familiar'}
CONDITIONS = ('duplicate_reference', 'high_parallax')
SYSTEMS = ['pi3', 'da3nested', 'da3', 'vggt_omega', 'pi3x', 'fast3r', 'vggt', 'mapanything']
SEEDS = {'fast3r': [0, 1, 2, 3, 4]}
RATIOS = [1.15, 1.3, 1.5, 2., 3.]
RATIO_KEYS = ['r1.15', 'r1.3', 'r1.5', 'r2', 'r3']
SMALL, LARGE = [1.15, 1.3], 3.
N_LAYOUTS, MIN_VALID, DUP_MAX, EQ_BOUND, ALPHA = 16, 13, .05, .15, .05
H1_SYSTEMS = ['vggt', 'mapanything']


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------- readout (truth is read only here)
def truth_reference(ds, group, world):
    """(truth depth, object id, K) of camera 1; ids 1 target, 2 reference object (the box)."""
    z = np.load(ds/'evaluation'/f'{group}-{world}-v00.npz')
    job = json.loads((ds/'work'/group/'job.json').read_text())
    n = job['resolution']; f = job['focal_fraction']*n
    K = np.array([[f, 0, (n - 1)/2], [0, f, (n - 1)/2], [0, 0, 1]], float)
    return z['depth_camera_z'].astype(float), z['object_id'], K


def depth_ratio(depth, oid):
    ok = np.isfinite(depth) & (depth > 0)
    t, r = depth[(oid == 1) & ok], depth[(oid == 2) & ok]
    return float(np.median(t)/np.median(r)) if len(t) and len(r) else None


def log_gain(pa, pb, ta, tb):
    if None in (pa, pb) or pa <= 0 or pb <= 0:
        return None
    return float(np.log(pb/pa)/np.log(tb/ta))


def depth_gain(ds, group, pred):
    """pred[w] = predicted camera-1 depth map (camera z) for w in 'ab'."""
    (da, oa, _), (db, ob, _) = truth_reference(ds, group, 'a'), truth_reference(ds, group, 'b')
    if not np.array_equal(oa, ob):
        raise ValueError(f'{group}: camera-1 object ids differ between worlds')
    return log_gain(depth_ratio(pred['a'], oa), depth_ratio(pred['b'], oa), depth_ratio(da, oa), depth_ratio(db, oa))


# ---------------------------------------------------------------- statistics
def sign_test(diffs):
    """Exact one-sided sign test of 'diff > 0'; zero differences dropped."""
    d = [x for x in diffs if x != 0]; n = len(d); k = sum(x > 0 for x in d)
    return {'n': n, 'positive': k, 'p': sum(math.comb(n, i) for i in range(k, n + 1))/2**n if n else None}


def median_bounds(values, level=.95):
    """Distribution-free one-sided bounds for the median: upper = x_(u), smallest u with P(Bin(n,1/2) <= u-1) >= level;
    lower = x_(n+1-u)."""
    x = sorted(values); n = len(x)
    cdf = lambda j: sum(math.comb(n, i) for i in range(j + 1))/2**n
    u = next((u for u in range(1, n + 1) if cdf(u - 1) >= level), None)
    if u is None:
        return None, None
    return x[n - u], x[u - 1]


def holm(pvalues, alpha):
    """pvalues: {name: p or None}. Returns {name: rejected}; None p-values are not rejected and stay in the family."""
    order = sorted(pvalues, key=lambda k: (pvalues[k] is None, pvalues[k] if pvalues[k] is not None else 1))
    m, out, stop = len(order), {}, False
    for i, k in enumerate(order):
        rej = not stop and pvalues[k] is not None and pvalues[k] <= alpha/(m - i)
        stop = stop or not rej; out[k] = rej
    return out


def med(x):
    x = [v for v in x if v is not None]
    return statistics.median(x) if x else None


def combine_seeds(per_seed, seeds):
    """per_seed: {seed: {group: gain or None}} -> {group: median over seeds} (None unless every seed has a value)."""
    groups = sorted(set().union(*[set(d) for d in per_seed.values()])) if per_seed else []
    out = {}
    for g in groups:
        vals = [per_seed.get(s, {}).get(g) for s in seeds]
        out[g] = statistics.median(vals) if all(v is not None for v in vals) else None
    return out


# ---------------------------------------------------------------- collection
def condition_of(ds):
    v = json.loads((ds/'validation.json').read_text())
    return float(v['ratio']), v['orbit_set']


def accepted(ds):
    v = json.loads((ds/'validation.json').read_text())
    return sorted(r['group'] for r in v['records'] if r['status'] == 'ok')[:N_LAYOUTS]


def report_gains(path):
    """{condition: {group: gain}} of one run report."""
    run = json.loads(Path(path).read_text()); ds = Path(run['dataset']); pred = {}
    for c in run['cases']:
        if c.get('status') != 'ok' or c['condition'] not in CONDITIONS:
            continue
        f = Path(path).parent/c['prediction_file']
        if file_sha256(f) != c['prediction_sha256']:
            raise ValueError(f'prediction hash mismatch {f}')
        z = np.load(f)
        pred[(c['assembly_group'], c['world'], c['condition'])] = z['canonical/depth_camera_z'][0].astype(float)
    out = collections.defaultdict(dict)
    for g in sorted({k[0] for k in pred}):
        for cond in CONDITIONS:
            if (g, 'a', cond) in pred and (g, 'b', cond) in pred:
                out[cond][g] = depth_gain(ds, g, {w: pred[(g, w, cond)] for w in 'ab'})
    return run, ds, out


def collect(reports):
    """G[(system, cell, r, set, condition)] = {group: gain}, seeds combined."""
    raw = collections.defaultdict(lambda: collections.defaultdict(dict)); seen = set(); layouts = {}
    for path in reports:
        run, ds, gains = report_gains(path)
        cell = CELLS[ds.parent.name]
        r, s = condition_of(ds); m = run['model']; seed = run['plan'].get('seed_per_sequence', 0)
        if seed not in SEEDS.get(m, [0]):
            raise ValueError(f'{path}: seed {seed} not configured for {m}')
        if (m, cell, r, s, seed) in seen:
            raise ValueError(f'two reports for {m} {cell} r={r} {s} seed {seed}')
        seen.add((m, cell, r, s, seed)); layouts.setdefault(cell, accepted(ds))
        for cond, d in gains.items():
            raw[(m, cell, r, s, cond)][seed] = {g: d.get(g) for g in layouts[cell]}
    if len({c.split('_')[0] for c in layouts}) != 1:
        raise ValueError('score one scene per call')
    return {k: combine_seeds(v, SEEDS.get(k[0], [0])) for k, v in raw.items()}, layouts


# ---------------------------------------------------------------- analysis
def analyse(G, layouts):
    cells = sorted(layouts)
    hp = lambda m, c, r, s='default': G.get((m, c, r, s, 'high_parallax'), {})
    valid = {}
    for (m, c, r, s, cond), d in G.items():
        if cond != 'high_parallax' or s != 'default':
            continue
        dup = med(G.get((m, c, r, s, 'duplicate_reference'), {}).values())
        n = sum(v is not None for v in d.values())
        valid[(m, c, r, s)] = dup is not None and abs(dup) <= DUP_MAX and n >= MIN_VALID
    out = {'cells': cells, 'curves': {}, 'tests': {}, 'validity': {f'{k[0]}|{k[1]}|r{k[2]:g}': v for k, v in valid.items()}}
    for m in SYSTEMS:
        for c in cells:
            out['curves'][f'{m}|{c}'] = {f'r{r:g}': {'median': med(hp(m, c, r).values()),
                                                      'bounds': median_bounds([v for v in hp(m, c, r).values() if v is not None]),
                                                      'valid': valid.get((m, c, r, 'default'))} for r in RATIOS}

    def small_minus_large(m):
        ds, ok = [], all(valid.get((m, c, r, 'default'), False) for c in cells for r in SMALL + [LARGE])
        for c in cells:
            for g in layouts[c]:
                sm = [hp(m, c, r).get(g) for r in SMALL]; lg = hp(m, c, LARGE).get(g)
                if None not in sm and lg is not None:
                    ds.append(sum(sm)/len(sm) - lg)
        return ds, ok
    p = {}
    for m in H1_SYSTEMS:
        ds, ok = small_minus_large(m); t = sign_test(ds)
        out['tests'][f'H1_{m}'] = {**t, 'median_diff': med(ds), 'valid': ok}; p[f'H1_{m}'] = t['p'] if ok else None
    ds, ok = small_minus_large('pi3'); lo, hi = median_bounds(ds)
    out['tests']['H1c_pi3_flat'] = {'median_diff': med(ds), 'lower': lo, 'upper': hi, 'n': len(ds), 'valid': ok,
                                    'supported': bool(ok and lo is not None and lo >= -EQ_BOUND and hi <= EQ_BOUND)}
    p['H1c_pi3_flat'] = None
    rej = holm(p, ALPHA)
    for k in p:
        if k.startswith('H1_'):
            out['tests'][k]['supported'] = bool(rej[k])
    return out


def tolerance(curves, cells, s):
    meds = []
    for r in RATIO_KEYS:
        v = [curves[f'{s}|{c}'][r]['median'] for c in cells]
        if None in v:
            return None
        meds.append(statistics.median(v))
    return sum(meds)/len(meds)


def spearman_exact(a, b):
    rank = lambda v: np.argsort(np.argsort(v)); rho = lambda x, y: float(np.corrcoef(rank(x), rank(y))[0, 1])
    r0 = rho(a, b)
    return r0, sum(rho(a, list(q)) >= r0 - 1e-12 for q in itertools.permutations(b))/math.factorial(len(b))


def replicate(res, classroom):
    """R2 against a Classroom score file, and Holm over R1a (VGGT), R1b (MapAnything) and R2."""
    tol_c = {s: tolerance(classroom['curves'], classroom['cells'], s) for s in SYSTEMS}
    tol = {s: tolerance(res['curves'], res['cells'], s) for s in SYSTEMS}
    res['tolerance'] = tol; res['tolerance_classroom'] = tol_c
    if None in tol.values() or None in tol_c.values():
        res['tests']['R2_tolerance_replicates'] = {'spearman': None, 'p': None}
    else:
        r0, p = spearman_exact([tol_c[s] for s in SYSTEMS], [tol[s] for s in SYSTEMS])
        res['tests']['R2_tolerance_replicates'] = {'spearman': r0, 'p': p}
    p = {'R1a_vggt': res['tests']['H1_vggt']['p'] if res['tests']['H1_vggt']['valid'] else None,
         'R1b_mapanything': res['tests']['H1_mapanything']['p'] if res['tests']['H1_mapanything']['valid'] else None,
         'R2_tolerance_replicates': res['tests']['R2_tolerance_replicates']['p']}
    rej = holm(p, ALPHA)
    res['replication'] = {k: {'p': p[k], 'holm_rejected': rej[k]} for k in p}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('reports', nargs='+', type=Path); ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--classroom-score', type=Path)
    a = ap.parse_args()
    G, layouts = collect(a.reports)
    res = analyse(G, layouts)
    if a.classroom_score:
        res = replicate(res, json.loads(a.classroom_score.read_text()))
    res['reports'] = [str(p) for p in a.reports]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(res, indent=1, default=float) + '\n'); print('wrote', a.output)


if __name__ == '__main__':
    main()
