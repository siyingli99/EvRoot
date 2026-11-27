"""Run the TIDES re-implementation (separate folder + environment) on a scene recipe.

Location/interpreter: experiments/configs/paper_r6/tides.yaml (root, python), overridable with
EVENTGS_TIDES_ROOT / EVENTGS_TIDES_PYTHON.  The renderer environment variables of the
calling process are inherited, so TIDES renders exactly the same signal.
Variant names:  tides_<rate>       linear model, fixed step 1/rate
                tidesq_<rate>      quadratic model, fixed step
                tidesadapt_<rate>  linear model, adaptive step (base 1/rate, down to 0.1/rate)
Round-7 robustness variants (suffix letters after the kind):
                ...b   emission gate b >= b_min at either step end (round 6: step start only)
                ...n   emission gate off (b_min = 0): events also where the accumulated opacity is < 1e-3
                ...bc / ...nc   as b / n + catch-up of crossings revealed by the next render (linear models)
                e.g. tidesb_16000, tidesn_16000, tidesnc_16000, tidesqn_16000, tidesadaptn_16000
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]


def tides_settings():
    cfg = yaml.safe_load((ROOT / 'experiments/configs/paper_r6/tides.yaml').read_text())
    root = Path(os.environ.get('EVENTGS_TIDES_ROOT', cfg['root']))
    root = root if root.is_absolute() else (ROOT / root).resolve()
    py = os.environ.get('EVENTGS_TIDES_PYTHON', cfg.get('python')) or sys.executable
    return root, py, cfg


BASE_KINDS = ('tidesadapt', 'tidesq', 'tides')        # longest first


def _split_kind(kind):
    for b in BASE_KINDS:
        if kind.startswith(b) and kind[len(b):] in ('', 'b', 'bc', 'n', 'nc'):
            return b, kind[len(b):]
    raise ValueError(f'not a TIDES variant: {kind}')


def parse_variant(name):
    kind, rate = name.split('_')
    base, suffix = _split_kind(kind)
    rate = float(rate)
    model = 'quadratic' if base == 'tidesq' else 'linear'
    schedule = 'adaptive' if base == 'tidesadapt' else 'fixed'
    out = dict(model=model, schedule=schedule, base_dt=1.0 / rate)
    if suffix.startswith('b'):
        out['gate_mode'] = 'either'
    if suffix.startswith('n'):
        out['b_min'] = 0.0
    if suffix.endswith('c'):
        if model != 'linear':
            raise ValueError('catch-up applies to the linear model only')
        out['catch_up'] = True
    return out


def is_tides(name):
    try:
        _split_kind(name.split('_')[0]); return '_' in name
    except ValueError:
        return False


def run_tides(variant, scene_recipe, session, start, end, contrast_positive, contrast_negative, workdir: Path,
              initial_reference=None):
    """Returns (dict x,y,t,p numpy arrays, diag dict)."""
    root, py, cfg = tides_settings()
    workdir.mkdir(parents=True, exist_ok=True)
    tcfg = dict(cfg.get('defaults', {})) | parse_variant(variant) | dict(contrast_positive=contrast_positive,
                                                                       contrast_negative=contrast_negative)
    rec = dict(scene=scene_recipe, session=session, start=start, end=end, tides=tcfg, initial_reference=None)
    if initial_reference is not None:
        np.save(workdir / f'{variant}_initial_reference.npy', np.asarray(initial_reference, dtype=np.float64))
        rec['initial_reference'] = str((workdir / f'{variant}_initial_reference.npy').resolve())
    rp = workdir / f'{variant}_recipe.json'; rp.write_text(json.dumps(rec, indent=1, default=float))
    out = workdir / variant
    t0 = time.perf_counter()
    with open(workdir / f'{variant}.log', 'w') as log:
        subprocess.check_call([py, str(root / 'tides_run.py'), '--repo', str(ROOT), '--recipe', str(rp.resolve()),
                               '--out', str(out.resolve())], stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy())
    with np.load(out / 'events.npz') as z:
        ev = {k: z[k] for k in 'xytp'}
    diag = json.loads((out / 'diag.json').read_text()); diag['subprocess_wall_s'] = time.perf_counter() - t0
    diag['tides_python'] = py; diag['tides_root'] = str(root)
    return ev, diag
