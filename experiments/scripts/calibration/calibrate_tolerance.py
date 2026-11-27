#!/usr/bin/env python3
"""Tolerance calibration (supplementary material).

Re-simulates frontier windows against a reference with a 4x finer step (0.977 us) and stores
EvRoot at several time tolerances plus 64 kHz frames, so that the realized timing error can be
compared with the prescribed tolerance.

  python experiments/scripts/calibration/calibrate_tolerance.py --cells 024_w0 032_w0 086_w0 120_w0
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import torch  # noqa: E402
import yaml  # noqa: E402

import experiments.scripts.validate_inference as vi  # noqa: E402
from experiments.scripts.paper_r5.common import configure_inference_env  # noqa: E402
from experiments.scripts.paper_r5.synthetic import _settings_for, manifest_windows  # noqa: E402

VARIANTS = ['direct_tol1', 'direct_tol2', 'direct_tol4', 'direct_tol8', 'direct_tol16', 'rgb_64000']


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cells', nargs='+', default=['024_w0', '032_w0', '086_w0', '120_w0'], help='<scene>_<window>')
    ap.add_argument('--output', type=Path, default=ROOT / 'outputs/calibration')
    ap.add_argument('--fine-dt', type=float, default=0.9765625e-6)
    a = ap.parse_args()
    inf = yaml.safe_load((ROOT / 'configs/inference_r5.yaml').read_text())
    configure_inference_env(inf)
    c = inf['event_time']; eps = inf['renderer']['luminance_epsilon']
    for cell in a.cells:
        sid, wid = cell.split('_'); w = manifest_windows(sid)[wid]
        start = float(w['start']); dur = float(w['duration'])
        scene = vi.build_scene(ROOT, sid, 'ego_actor', start, dur, 346, 260, full_scene=True)
        d = a.output / cell; d.mkdir(parents=True, exist_ok=True)
        if not (d / 'ref_fine.npz').exists():
            t0 = time.time()
            ref = vi.oracle(scene, start, start + dur, a.fine_dt, c['contrast_positive'], c['contrast_negative'], eps, 0.5,
                            independent_projection=True)
            vi.save_events(str(d / 'ref_fine.npz'), ref)
            print(cell, 'fine reference', len(ref.t), f'{time.time() - t0:.1f}s', flush=True)
        for v in VARIANTS:
            if (d / f'{v}.npz').exists():
                continue
            vv, s = _settings_for(v, inf); t0 = time.time()
            ev, state, diag = vi.run(scene, start, start + dur, vv, s)
            vi.save_events(str(d / f'{v}.npz'), ev)
            q = diag.get('total_Q')
            (d / f'{v}.json').write_text(json.dumps(dict(wall=time.time() - t0, Q=float(q) if isinstance(q, (int, float)) else None)))
            print(cell, v, len(ev.t), flush=True)
        del scene; torch.cuda.empty_cache()
    summarize(a.output, a.cells)
    return 0


def summarize(out: Path, cells) -> None:
    """Per variant and cell: share of fine-reference events not matched within the variant's own
    tolerance (direct_tol<x>: x us; rgb_64000: 4 us), and F1 at 5 us against the fine reference."""
    from evroot.evaluation.event_matching import match_events
    rows = []
    for cell in cells:
        d = out / cell
        ref = vi.load_events(str(d / 'ref_fine.npz'))
        for v in VARIANTS:
            pred = vi.load_events(str(d / f'{v}.npz'))
            tol = float(v.split('_tol')[1]) * 1e-6 if '_tol' in v else 4e-6
            own = match_events(pred, ref, time_tolerance=tol, protocol='maximum_v2')
            f5 = match_events(pred, ref, time_tolerance=5e-6, protocol='maximum_v2')
            rows.append(dict(cell=cell, variant=v, tolerance_us=tol * 1e6, exceed_fraction=1.0 - float(own['recall']),
                             f1_5us=float(f5['f1']), **json.loads((d / f'{v}.json').read_text())))
    (out / 'summary.json').write_text(json.dumps(rows, indent=2))
    lines = ['| variant | tol (us) | mean share beyond tol | mean F1@5us |', '|---|---|---|---|']
    for v in VARIANTS:
        r = [x for x in rows if x['variant'] == v]
        lines.append(f"| {v} | {r[0]['tolerance_us']:g} | {sum(x['exceed_fraction'] for x in r) / len(r):.4%} | "
                     f"{sum(x['f1_5us'] for x in r) / len(r):.4%} |")
    (out / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    raise SystemExit(main())
