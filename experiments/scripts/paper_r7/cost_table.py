#!/usr/bin/env python3
"""Round-7 cost table (CPU, reads finished runs only).

Cost unit: full-frame-equivalent renders (FFE).  For the direct method = billed tangent queries
(sparse tiles counted by area), for TIDES = tangent renders (queries), for frame-driven
baselines = RGB frames.  NOTE: a tangent render (value + time derivative) costs more than an RGB
frame; wall time is therefore reported where it was measured on an exclusive GPU (synthetic
frontier) and, separately, as recorded (M3ED direct/TIDES; shared GPUs).
Sections: synthetic frontier (quality vs Q vs wall), M3ED (renders per 50 ms window + main
metrics), sim-to-real flow (renders per training segment + test EPE).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402


def med(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.median(v)) if v else float('nan')


def synthetic(path):
    if not path.is_file():
        return ['(synthetic summary missing)']
    s = json.loads(path.read_text())
    out = ['## Synthetic frontier (exclusive GPU, 346x260)', '', '| method | F1@5us event | F1@5us macro | median wall s | median Q |', '|---|---|---|---|---|']
    for k, v in sorted(s.items()):
        if not k.startswith('frontier/'):
            continue
        out.append(f'| {k.split("/")[-1]} | {v["f1_event"].get("5e-06", float("nan")):.5f} | {v["f1_macro_all"]:.5f} | '
                   f'{v["wall_median"]:.2f} | {v["Q_median"] if v["Q_median"] is not None else float("nan"):.3f} |')
    return out


def renders_of(method, run):
    if method.startswith('street_event_gs'):
        return run.get('full_frame_equivalent_renders'), run.get('wall_s')
    if 'queries' in run:
        return run.get('queries'), run.get('wall_seconds')
    return run.get('frames'), None


def m3ed(json_paths):
    rows = []
    for p in json_paths:
        if p.is_file():
            rows += json.loads(p.read_text())['rows']
    if not rows:
        return ['(M3ED summaries missing)']
    g = defaultdict(lambda: defaultdict(list))
    for r in rows:
        n, w = renders_of(r['method'], r.get('run', {}))
        m = r['metrics']; ts = m['timing_structure']
        for k, v in (('renders', n), ('wall', w), ('voxel', m['voxel_grid']['cosine']), ('count_err', m['event_count_relative_error']),
                     ('chamfer_motion', ts.get('chamfer_motion')), ('w1', ts.get('log_isi_w1')), ('ig_nll_robust', ts.get('ig_nll_robust'))):
            g[r['method']][k].append(v)
    out = ['## M3ED (per 50 ms window incl. 10 ms warm-up; medians over windows x seeds)', '',
           '| method | renders (FFE) | wall s (recorded) | voxel cos | count err | chamfer motion | log-ISI W1 | IG-NLL robust |', '|---|---|---|---|---|---|---|---|']
    order = sorted(g, key=lambda m: (not m.startswith('street_event_gs'), med(g[m]['renders'])))
    for mth in order:
        d = g[mth]
        out.append(f'| {mth} | {med(d["renders"]):.1f} | {med(d["wall"]):.1f} | {med(d["voxel"]):.4f} | {med(d["count_err"]):.4f} | '
                   f'{med(d["chamfer_motion"]):.3f} | {med(d["w1"]):.4f} | {med(d["ig_nll_robust"]):.3f} |')
    return out


def flow(root5, root6, summary):
    if not summary.is_file():
        return ['(flow summary missing)']
    s = json.loads(summary.read_text())
    per = defaultdict(list)
    for meta_p in sorted((root5 / 'events').glob('*/meta.json')):
        m5 = json.loads(meta_p.read_text()); p6 = root6 / 'events' / meta_p.parent.name / 'meta.json'
        m6 = json.loads(p6.read_text()) if p6.is_file() else {}
        m = {**m5, **m6}
        per['street_event_gs'].append(m.get('budget_ffe'))
        for proto in ('dense', 'budget', 'native', 'tides10x'):
            if f'frames_{proto}' in m:
                for b in ('rgb_float', 'esim_float', 'v2e_float', 'v2ehdr_float', 'dvs_voltmeter'):
                    per[b if proto == 'dense' else f'{b}@{proto}'].append(m[f'frames_{proto}'])
        for k, v in m.items():
            if k.startswith('tides_') and isinstance(v, dict):
                per[k[len('tides_'):]].append(v.get('queries'))
    out = ['## Sim-to-real flow (renders per 0.61 s training segment; test EPE mean +- std over 5 seeds)', '',
           '| training events | renders / segment | test EPE | dev_test EPE |', '|---|---|---|---|']
    names = sorted({k.split('/', 1)[1] for k in s if '/' in k and k.split('/')[0] == 'test'},
                   key=lambda n: s[f'test/{n}']['epe'][0])
    for n in names:
        t = s[f'test/{n}']['epe']; d = s.get(f'dev_test/{n}', {}).get('epe', [float('nan'), float('nan')])
        out.append(f'| {n} | {med(per.get(n, [])):.0f} | {t[0]:.3f} ± {t[1]:.3f} | {d[0]:.3f} ± {d[1]:.3f} |')
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, default=ROOT / 'outputs/cost_table.md')
    a = ap.parse_args()
    lines = ['# Cost table (round 7)', '', __doc__.split('\n\n')[1].replace('\n', ' '), '']
    lines += synthetic(ROOT / 'outputs/synthetic/r7/summary.json') + ['']
    lines += m3ed([ROOT / 'outputs/m3ed/r7/summary_full.json']) + ['']
    lines += flow(ROOT / 'outputs/sim2real_flow/inputs_r5', ROOT / 'outputs/sim2real_flow/r6', ROOT / 'outputs/sim2real_flow/r6/summary.json')
    a.output.parent.mkdir(parents=True, exist_ok=True); a.output.write_text('\n'.join(lines) + '\n'); print('\n'.join(lines))


if __name__ == '__main__':
    main()
