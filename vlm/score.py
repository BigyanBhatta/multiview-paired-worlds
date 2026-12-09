"""Score VLM responses. With several response files for one item, the LAST file's ok answer wins, so pass batch
files first and online files last. Statistics: exact one-sided sign tests over layouts (ties dropped), Holm within a
command, alpha 0.05.

  python vlm/score.py main --items data/items/items-study.jsonl --responses R.jsonl [...] [--json-out S.json]
      T1  close/far, MV, r = 3: switches b -> a3 in the true direction (close -> far) vs the reverse.
      T2  close/far, world a3: AUX right & MV wrong vs MV right & AUX wrong (pull of camera 1's image).
      T3  dist, MV, r = 3: distance gain g = log(d_b / d_a3) / log(true_b / true_a3) > 0.
      T4  dist, r = 3: AUX gain > MV gain.
      Validity: parse rate >= 0.9 and MV world-b close/far accuracy >= 0.6.
  python vlm/score.py dup --items ... --dup-items data/items/items-dup-study.jsonl --dup D.jsonl --main R.jsonl [...]
      T5  world a3: DUP right & MV wrong vs MV right & DUP wrong.
  python vlm/score.py gap --items ... --gap-items data/items/items-gap-study.jsonl --gap G.jsonl [...] --main R.jsonl [...]
      T6  MV, r = 3: the object-to-box distance is larger in world a3 than in world b.
      T7  MV, r = 3: per layout, gap gain > dist gain.  Plus the seed-1 retest of identical input.
  python vlm/score.py near --model flash|pro --items-dir data/items --near N.jsonl [...] --main R.jsonl [...] [--dup D.jsonl]
      T8  NEAR, MV: 'same' in b -> 'nearer' in a3 vs the reverse.
      T9-T11 (flash) world a3 close/far, share correct over seeds {0, 2, 3, 4}: AUX / DUP / FIL above MV.

Gains: 1 = the answer follows the true change, 0 = unchanged.
"""
import argparse
import collections
import json
import math
import random
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NUMERIC = {'size', 'dist', 'gap'}
SEEDS = (0, 2, 3, 4)


# ---------------------------------------------------------------- shared helpers
def parse(item, text):
    if not text:
        return None
    try:
        j = json.loads(text)
    except Exception:  # noqa: BLE001
        j = None
    if item['question'] in NUMERIC:
        v = j.get('value') if isinstance(j, dict) else None
        if v is None:
            m = re.search(r'[-+]?\d*\.?\d+', text)
            v = m.group(0) if m else None
        try:
            v = float(v)
        except (TypeError, ValueError):
            return None
        return v if v > 0 else None
    a = j.get('answer') if isinstance(j, dict) else None
    if a is None:
        m = re.search(r'\b([AB])\b', text.strip())
        a = m.group(1) if m else None
    return item['options'].get(a) if a else None


def sign_test(pos, neg):
    """Exact one-sided binomial p for pos > neg (ties already dropped)."""
    n = pos + neg
    if n == 0:
        return 1.0
    return sum(math.comb(n, k) for k in range(pos, n + 1)) / 2 ** n


def holm(ps):
    order = sorted(ps, key=ps.get); m = len(order); out = {}; running = 0.
    for i, k in enumerate(order):
        running = max(running, min(1., (m - i) * ps[k])); out[k] = running
    return out


def med(v):
    return round(statistics.median(v), 3) if v else None


def boot_ci(v, n=10000, seed=0):
    """95 % percentile bootstrap interval of the median."""
    if len(v) < 3:
        return None
    rng = random.Random(seed)
    meds = sorted(statistics.median(rng.choices(v, k=len(v))) for _ in range(n))
    return [round(meds[int(.025 * n)], 3), round(meds[int(.975 * n) - 1], 3)]


def read_items(*files):
    items = {}
    for f in files:
        items.update({x['item_id']: x for x in map(json.loads, open(f))})
    return items


def load(files, items):
    resp = {}
    for f in files:
        for r in map(json.loads, open(f)):
            if r.get('status') == 'ok' and r['item_id'] in items:
                resp[r['item_id']] = r
    return {k: parse(items[k], r.get('text')) for k, r in resp.items()}


# ---------------------------------------------------------------- main items: T1-T4
def score_main(items, ans):
    by = {k: v for k, v in ans.items() if items[k]['set'] == 'rendered'}
    A = lambda g, w, c, q: by.get(f'{g}|{w}|{c}|{q}')  # noqa: E731
    T = lambda g, w, c, q: items.get(f'{g}|{w}|{c}|{q}', {}).get('truth')  # noqa: E731
    groups = sorted({items[k]['group'] for k in by})
    worlds = ['a1.15', 'a1.3', 'a1.5', 'a2', 'a3']
    res = {'tests': {}, 'descriptive': {}}
    tp = tn = 0
    for g in groups:
        if T(g, 'b', 'MV', 'pos') != 'close' or T(g, 'a3', 'MV', 'pos') != 'far':
            continue
        b, a = A(g, 'b', 'MV', 'pos'), A(g, 'a3', 'MV', 'pos')
        if b is None or a is None:
            continue
        tp += b == 'close' and a == 'far'; tn += b == 'far' and a == 'close'
    res['tests']['T1'] = {'true_changes': tp, 'reverse_changes': tn, 'p': sign_test(tp, tn)}
    up = dn = 0
    for g in groups:
        t = T(g, 'a3', 'MV', 'pos'); m, x = A(g, 'a3', 'MV', 'pos'), A(g, 'a3', 'AUX', 'pos')
        if t != 'far' or m is None or x is None:
            continue
        up += x == t and m != t; dn += m == t and x != t
    res['tests']['T2'] = {'aux_right_mv_wrong': up, 'mv_right_aux_wrong': dn, 'p': sign_test(up, dn)}

    def gain(g, c, w):
        db, da = A(g, 'b', c, 'dist'), A(g, w, c, 'dist')
        tb, ta = T(g, 'b', c, 'dist'), T(g, w, c, 'dist')
        if None in (db, da, tb, ta) or db <= 0 or da <= 0:
            return None
        return math.log(db / da) / math.log(tb / ta)
    gm = {g: gain(g, 'MV', 'a3') for g in groups}
    ga = {g: gain(g, 'AUX', 'a3') for g in groups}
    v = [x for x in gm.values() if x is not None]
    res['tests']['T3'] = {'positive': sum(x > 0 for x in v), 'negative': sum(x < 0 for x in v),
                          'median_gain': med(v), 'p': sign_test(sum(x > 0 for x in v), sum(x < 0 for x in v))}
    d = [ga[g] - gm[g] for g in groups if ga[g] is not None and gm[g] is not None]
    res['tests']['T4'] = {'aux_higher': sum(x > 0 for x in d), 'mv_higher': sum(x < 0 for x in d),
                          'median_difference': med(d), 'p': sign_test(sum(x > 0 for x in d), sum(x < 0 for x in d))}
    adj = holm({k: t['p'] for k, t in res['tests'].items()})
    for k in res['tests']:
        res['tests'][k]['p_holm'] = adj[k]; res['tests'][k]['rejected'] = adj[k] < .05
    for c in ['MV', 'AUX', 'MVL']:
        for w in ['b'] + worlds:
            acc = [A(g, w, c, 'pos') == T(g, w, c, 'pos') for g in groups
                   if A(g, w, c, 'pos') is not None and T(g, w, c, 'pos') in ('close', 'far')]
            row = {'pos_accuracy': round(sum(acc) / len(acc), 3) if acc else None, 'n_pos': len(acc)}
            if w != 'b':
                row['dist_gain_median'] = med([x for x in (gain(g, c, w) for g in groups) if x is not None])
                sg = []
                for g in groups:
                    sb, sa, tb, ta = A(g, 'b', c, 'size'), A(g, w, c, 'size'), T(g, 'b', c, 'size'), T(g, w, c, 'size')
                    if None not in (sb, sa) and sb > 0 and sa > 0:
                        sg.append(math.log(sb / sa) / math.log(tb / ta))
                row['size_gain_median'] = med(sg)
            res['descriptive'][f'{c}|{w}'] = row
    ref = [A(g, 'b', 'REF', 'pos') for g in groups]
    res['descriptive']['REF|b|pos_answers'] = dict(collections.Counter(ref))
    mvb = [A(g, 'b', 'MV', 'pos') == T(g, 'b', 'MV', 'pos') for g in groups
           if A(g, 'b', 'MV', 'pos') is not None and T(g, 'b', 'MV', 'pos') == 'close']
    res['validity_b_accuracy'] = round(sum(mvb) / len(mvb), 3) if mvb else None
    return res


def cmd_main(a):
    items = read_items(*a.items)
    resp = {}
    for f in a.responses:
        for r in map(json.loads, open(f)):
            if r.get('status') == 'ok' and r['item_id'] in items:
                resp[r['item_id']] = r
    models = {r['model'] for r in resp.values()}
    assert len(models) == 1, models
    ans = {k: parse(items[k], r.get('text')) for k, r in resp.items()}
    ks = [k for k in ans if items[k]['set'] == 'rendered']
    out = {'model': models.pop(), 'parse': {'n': len(ks), 'rate': round(sum(ans[k] is not None for k in ks) / len(ks), 4)}}
    out['rendered'] = score_main(items, ans)
    out['rendered']['valid'] = out['parse']['rate'] >= .9 and (out['rendered']['validity_b_accuracy'] or 0) >= .6
    return out


# ---------------------------------------------------------------- DUP: T5
def score_dup(items, ans):
    groups = sorted({x['group'] for x in items.values() if x['condition'] == 'DUP'})

    def right(g, w, c):  # None: unanswered, unparsed, or no correct option (truth 'ambiguous')
        k = f'{g}|{w}|{c}|pos'
        if k not in ans or ans[k] is None or items[k]['truth'] not in items[k]['options'].values():
            return None
        return ans[k] == items[k]['truth']
    out = {'accuracy': {}, 'n_layouts': len(groups)}
    for w in ('b', 'a2', 'a3'):
        for c in ('MV', 'DUP', 'AUX'):
            v = [right(g, w, c) for g in groups if f'{g}|{w}|{c}|pos' in items]
            v = [x for x in v if x is not None]
            out['accuracy'][f'{c}|{w}'] = {'acc': round(sum(v) / len(v), 3) if v else None, 'n': len(v)}

    def contrast(w, c1, c2):
        up = dn = 0
        for g in groups:
            a, b = right(g, w, c1), right(g, w, c2)
            if a is None or b is None:
                continue
            up += a and not b; dn += b and not a
        return {f'{c1}_right_{c2}_wrong': up, f'{c2}_right_{c1}_wrong': dn, 'p': sign_test(up, dn)}
    t5 = contrast('a3', 'DUP', 'MV'); t5['rejected'] = t5['p'] < .05
    out['tests'] = {'T5': t5}
    out['descriptive'] = {'DUP_vs_MV_a2': contrast('a2', 'DUP', 'MV'), 'AUX_vs_DUP_a3': contrast('a3', 'AUX', 'DUP')}
    return out


def cmd_dup(a):
    items = read_items(a.items)
    dup = read_items(a.dup_items)
    items.update(dup)
    ans = load(a.main, {k: v for k, v in items.items() if v['condition'] in ('MV', 'AUX')})
    ans.update(load(a.dup, dup))
    n_dup = sum(1 for k in dup if k in ans)
    return {'dup_answered': n_dup, 'dup_items': len(dup),
            'dup_parse_rate': round(sum(ans[k] is not None for k in dup if k in ans) / max(n_dup, 1), 4), **score_dup(items, ans)}


# ---------------------------------------------------------------- GAP and retest: T6, T7
def score_gap(items, ans):
    groups = sorted({x['group'] for x in items.values() if x.get('amendment') == 8})
    A = lambda k: ans.get(k)  # noqa: E731

    def gap_gain(g, c):
        xb, xa = A(f'{g}|b|{c}|gap'), A(f'{g}|a3|{c}|gap')
        if not xb or not xa:
            return None
        tb, ta = items[f'{g}|b|{c}|gap']['truth'], items[f'{g}|a3|{c}|gap']['truth']
        return math.log(xa / xb) / math.log(ta / tb)

    def reg_gain(g, c, q):   # dist / size gain as in score_main: log(x_b / x_a3) / log(true_b / true_a3)
        xb, xa = A(f'{g}|b|{c}|{q}'), A(f'{g}|a3|{c}|{q}')
        if not xb or not xa:
            return None
        tb, ta = items[f'{g}|b|{c}|{q}']['truth'], items[f'{g}|a3|{c}|{q}']['truth']
        return math.log(xb / xa) / math.log(tb / ta)

    out = {'n_layouts': len(groups), 'tests': {}, 'descriptive': {}}
    gm = {g: gap_gain(g, 'MV') for g in groups}
    v = [x for x in gm.values() if x is not None]
    t6 = {'larger_in_a3': sum(x > 0 for x in v), 'smaller_in_a3': sum(x < 0 for x in v), 'ties': sum(x == 0 for x in v)}
    t6['p'] = sign_test(t6['larger_in_a3'], t6['smaller_in_a3'])
    dm = {g: reg_gain(g, 'MV', 'dist') for g in groups}
    d = [gm[g] - dm[g] for g in groups if gm[g] is not None and dm[g] is not None]
    t7 = {'gap_gain_higher': sum(x > 0 for x in d), 'dist_gain_higher': sum(x < 0 for x in d), 'ties': sum(x == 0 for x in d)}
    t7['p'] = sign_test(t7['gap_gain_higher'], t7['dist_gain_higher'])
    ph = holm({'T6': t6['p'], 'T7': t7['p']})
    for k, t in (('T6', t6), ('T7', t7)):
        t['p_holm'] = ph[k]; t['rejected'] = ph[k] < .05
        out['tests'][k] = t

    for c in ('MV', 'AUX'):
        vals = [x for x in (gap_gain(g, c) for g in groups) if x is not None]
        same = [A(f'{g}|b|{c}|gap') == A(f'{g}|a3|{c}|gap') for g in groups
                if A(f'{g}|b|{c}|gap') and A(f'{g}|a3|{c}|gap')]
        out['descriptive'][f'gap_gain_{c}'] = {
            'median': med(vals), 'ci95': boot_ci(vals), 'n': len(vals),
            'up': sum(x > 0 for x in vals), 'down': sum(x < 0 for x in vals),
            'same_answer_share': round(sum(same) / len(same), 3) if same else None}
        out['descriptive'][f'gap_answers_{c}'] = {
            'median_b_cm': med([A(f'{g}|b|{c}|gap') for g in groups if A(f'{g}|b|{c}|gap')]),
            'median_a3_cm': med([A(f'{g}|a3|{c}|gap') for g in groups if A(f'{g}|a3|{c}|gap')]),
            'median_true_b_cm': med([items[f'{g}|b|{c}|gap']['truth'] for g in groups]),
            'median_true_a3_cm': med([items[f'{g}|a3|{c}|gap']['truth'] for g in groups])}
    out['descriptive']['dist_gain_MV'] = {'median': med([x for x in dm.values() if x is not None]),
                                          'n': sum(x is not None for x in dm.values())}

    rt = {}
    for w in ('b', 'a3'):
        k0 = [f'{g}|{w}|MV|pos' for g in groups]
        pairs = [(A(k), A(k + '|RT'), items[k]['truth']) for k in k0 if A(k) and A(k + '|RT')]
        determinate = [(a, b, t) for a, b, t in pairs if t in ('close', 'far')]
        rt[f'pos_{w}'] = {
            'n': len(pairs), 'agree_share': round(sum(a == b for a, b, _ in pairs) / len(pairs), 3) if pairs else None,
            'acc_seed0': round(sum(a == t for a, _, t in determinate) / len(determinate), 3) if determinate else None,
            'acc_seed1': round(sum(b == t for _, b, t in determinate) / len(determinate), 3) if determinate else None,
            'seed0_right_seed1_wrong': sum(a == t and b != t for a, b, t in determinate),
            'seed1_right_seed0_wrong': sum(b == t and a != t for a, b, t in determinate)}
    for q in ('dist', 'size'):
        k0 = [f'{g}|b|MV|{q}' for g in groups]
        pairs = [(A(k), A(k + '|RT')) for k in k0 if A(k) and A(k + '|RT')]
        pg = [abs(math.log(b / a)) / math.log(3) for a, b in pairs]
        between = [abs(x) for x in (reg_gain(g, 'MV', q) for g in groups) if x is not None]
        same_between = [A(f'{g}|b|MV|{q}') == A(f'{g}|a3|MV|{q}') for g in groups
                        if A(f'{g}|b|MV|{q}') and A(f'{g}|a3|MV|{q}')]
        p95 = sorted(pg)[max(0, math.ceil(.95 * len(pg)) - 1)] if pg else None
        rt[f'{q}_b'] = {
            'n': len(pairs), 'differ_share': round(sum(a != b for a, b in pairs) / len(pairs), 3) if pairs else None,
            'pseudo_gain_abs_median': med(pg), 'pseudo_gain_abs_p95': round(p95, 3) if p95 is not None else None,
            'between_world_differ_share': round(1 - sum(same_between) / len(same_between), 3) if same_between else None,
            'between_world_gain_abs_median': med(between),
            'between_world_gain_abs_above_retest_p95': (round(sum(x > p95 for x in between) / len(between), 3)
                                                        if between and p95 is not None else None)}
    out['descriptive']['retest'] = rt
    return out


def cmd_gap(a):
    items = read_items(a.items)
    gap = read_items(a.gap_items)
    items.update(gap)
    groups = {x['group'] for x in gap.values()}
    main = {k: v for k, v in items.items() if v.get('amendment') != 8 and v['group'] in groups}
    ans = load(a.main, main)
    ans.update(load(a.gap, gap))
    n = sum(1 for k in gap if k in ans)
    out = {'gap_items': len(gap), 'gap_answered': n,
           'gap_parse_rate': round(sum(ans[k] is not None for k in gap if k in ans) / max(n, 1), 4), **score_gap(items, ans)}
    out['valid'] = out['gap_answered'] == len(gap) and out['gap_parse_rate'] >= .9
    return out


# ---------------------------------------------------------------- NEAR, resampling, filler: T8-T11
def score_near(items, near, ans, model):
    groups = sorted({x['group'] for x in near.values()})
    A = ans.get
    out = {'model': model, 'n_layouts': len(groups), 'tests': {}, 'descriptive': {}}
    up = down = both = 0
    for g in groups:
        xb, xa = A(f'{g}|b|MV|near'), A(f'{g}|a3|MV|near')
        if xb and xa:
            both += 1
            up += xb == 'same' and xa == 'nearer'
            down += xb == 'nearer' and xa == 'same'
    tests = {'T8': {'same_to_nearer': up, 'nearer_to_same': down, 'layouts_both': both, 'p': sign_test(up, down)}}
    acc_near = {}
    for c in ('MV', 'AUX'):
        for w in ('b', 'a3'):
            v = [(A(f'{g}|{w}|{c}|near'), near[f'{g}|{w}|{c}|near']['truth']) for g in groups if f'{g}|{w}|{c}|near' in near]
            v = [(a, t) for a, t in v if a]
            if v:
                acc_near[f'{c}|{w}'] = {'n': len(v), 'acc': round(sum(a == t for a, t in v) / len(v), 3)}
    out['descriptive']['near_accuracy'] = acc_near
    if model == 'flash':
        def key(g, c, s):
            base = f'{g}|a3|{c}|pos'
            return base if s == 0 else f'{base}|S{s}'

        share = {}
        for c in ('MV', 'AUX', 'MVL', 'DUP', 'FIL'):
            share[c] = {}
            for g in groups:
                v = [A(key(g, c, s)) for s in SEEDS]
                v = [x for x in v if x]
                if len(v) == len(SEEDS):
                    share[c][g] = sum(x == 'far' for x in v) / len(v)
        for name, c in (('T9', 'AUX'), ('T10', 'DUP'), ('T11', 'FIL')):
            d = [share[c][g] - share['MV'][g] for g in groups if g in share[c] and g in share['MV']]
            pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
            tests[name] = {'higher_than_MV': pos, 'lower_than_MV': neg, 'ties': len(d) - pos - neg, 'p': sign_test(pos, neg)}
        out['descriptive']['a3_share_correct_mean'] = {c: round(sum(v.values()) / len(v), 3) if v else None
                                                       for c, v in share.items()}
        out['descriptive']['a3_layouts_with_all_seeds'] = {c: len(v) for c, v in share.items()}
        for x, y in (('FIL', 'DUP'), ('MVL', 'MV'), ('FIL', 'AUX')):
            d = [share[x][g] - share[y][g] for g in groups if g in share[x] and g in share[y]]
            out['descriptive'][f'{x}_minus_{y}'] = {'higher': sum(v > 0 for v in d), 'lower': sum(v < 0 for v in d),
                                                    'ties': sum(v == 0 for v in d)}
        fb = [A(f'{g}|b|FIL|pos') for g in groups]
        tb = [items[f'{g}|b|MV|pos']['truth'] for g in groups]
        det = [(x, t) for x, t in zip(fb, tb) if x and t in ('close', 'far')]
        out['descriptive']['FIL_b_accuracy'] = round(sum(x == t for x, t in det) / len(det), 3) if det else None
    ph = holm({k: t['p'] for k, t in tests.items()})
    for k, t in tests.items():
        t['p_holm'] = ph[k]; t['rejected'] = ph[k] < .05
    out['tests'] = tests
    acc = acc_near.get('MV|a3', {}).get('acc')
    held = tests['T8']['rejected']
    # reading fixed in advance: relation_vs_number if T8 holds and a3 accuracy >= 0.7; camera_vs_object if T8 fails
    # or accuracy < 0.4; open otherwise
    out['near_reading'] = ('relation_vs_number' if held and acc is not None and acc >= .7 else
                           'camera_vs_object' if (not held) or (acc is not None and acc < .4) else 'open')
    return out


def cmd_near(a):
    d, s = Path(a.items_dir), a.split
    near = read_items(d/f'items-near-{s}{"-pro" if a.model == "pro" else ""}.jsonl')
    items = read_items(d/f'items-{s}.jsonl', d/f'items-dup-{s}.jsonl')
    items.update(near)
    groups = {x['group'] for x in near.values()}
    main = {k: v for k, v in items.items() if v.get('amendment') != 9 and v['group'] in groups}
    ans = load(a.main, main)
    if a.dup:
        ans.update(load(a.dup, main))
    near_ans = load(a.near, near)
    ans.update(near_ans)
    out = {'near_items': len(near), 'near_answered': len(near_ans),
           'near_parse_rate': round(sum(v is not None for v in near_ans.values()) / max(len(near_ans), 1), 4),
           **score_near(items, near, ans, a.model)}
    out['valid'] = out['near_answered'] == len(near) and out['near_parse_rate'] >= .9
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('main'); p.add_argument('--items', nargs='+', required=True); p.add_argument('--responses', nargs='+', required=True)
    p = sub.add_parser('dup'); p.add_argument('--items', required=True); p.add_argument('--dup-items', required=True)
    p.add_argument('--dup', nargs='+', required=True); p.add_argument('--main', nargs='+', required=True)
    p = sub.add_parser('gap'); p.add_argument('--items', required=True); p.add_argument('--gap-items', required=True)
    p.add_argument('--gap', nargs='+', required=True); p.add_argument('--main', nargs='+', required=True)
    p = sub.add_parser('near'); p.add_argument('--model', choices=['flash', 'pro'], required=True)
    p.add_argument('--items-dir', default=str(ROOT/'data/items')); p.add_argument('--split', default='study')
    p.add_argument('--near', nargs='+', required=True); p.add_argument('--main', nargs='+', required=True)
    p.add_argument('--dup', nargs='*', default=[])
    for p in sub.choices.values():
        p.add_argument('--json-out', default='')
    a = ap.parse_args()
    out = {'main': cmd_main, 'dup': cmd_dup, 'gap': cmd_gap, 'near': cmd_near}[a.cmd](a)
    print(json.dumps(out, indent=1))
    if a.json_out:
        json.dump(out, open(a.json_out, 'w'), indent=1)


if __name__ == '__main__':
    main()
