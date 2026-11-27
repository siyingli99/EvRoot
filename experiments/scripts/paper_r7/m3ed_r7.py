#!/usr/bin/env python3
"""Round-7 M3ED additions on the FROZEN round-6 scenes (no refinement, no new selection).

Stages:
  compare   for every complete round-6 compare cell (same selected scene, window, phase seed):
              * the direct method again (row street_event_gs_repro: determinism check vs round 6),
              * the direct method at looser, pre-registered time tolerances
                (rows street_event_gs_tol<us>; real-event metrics resolve ~ms, the default 4 us
                tolerance is the synthetic-accuracy operating point),
              * TIDES robustness variants (gate at either step end, + catch-up).
            Writes a normal compare_real_simulators run per cell (same metrics, same test events).
  fidelity  CPU only, offline, from SAVED predictions: agreement of every method with the
            near-continuous 4 kHz dense events of the SAME scene (rgb_float, round 6) and with
            the direct method: matched precision/recall/F1 at 0.25 / 1 ms, count ratio, and the
            fraction of opposite-polarity flips < 2 ms (overshoot signature); the same count /
            flip statistics for the real events of the window.  Separates "matches the scene"
            from "matches the sensor".
  summary   round-6 + round-7 runs aggregated together (cross-window tables), fidelity table.
Test events are read only by compare/fidelity/summary after predictions are frozen, as before.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from experiments.scripts.paper_r5.common import add_common_args, require_clean, run_cells, shard, write_json  # noqa: E402

CONFIG = ROOT / 'experiments/configs/paper_r7/m3ed_r7.yaml'


def load(path):
    cfg = yaml.safe_load(Path(path).read_text()); base = yaml.safe_load((ROOT / cfg['base_config']).read_text())
    cfg['_base'] = base
    if base.get('window_registry'):
        os.environ['EVENTGS_M3ED_WINDOW_REGISTRY'] = str((ROOT / base['window_registry']).resolve())
    for k, v in (base.get('renderer_env') or {}).items():
        os.environ[str(k)] = str(v)
    return cfg


def r6_cells(cfg):
    out = []
    for p in sorted((ROOT / cfg['r6_root'] / 'compare').glob('*/result.json')):
        if '.' in p.parent.name:
            continue
        r = json.loads(p.read_text())
        if r.get('status') != 'complete' or r.get('excluded'):
            continue
        c = r['cell']
        out.append(dict(stage='compare', key=c['key'], sequence=c['sequence'], window=c['window'], roi_preset=c['roi_preset'],
                        roi=c['roi'], seed=c['seed'], r6_cell=str(p.parent.relative_to(ROOT)),
                        tolerances_us=cfg['direct_tolerances_us'], tides_variants=cfg['tides_variants']))
    return out


def worker(cfg):
    def work(cell, cell_dir):
        r6 = ROOT / cell['r6_cell']
        args = cfg['_base']['compare_args']
        cmd = [sys.executable, str(ROOT / 'experiments/scripts/compare_real_simulators.py'), '--config', str(r6 / 'compare_config.yaml'),
               '--output', str(cell_dir / 'run'), '--window', cell['window'], '--phase-seed', str(cell['seed']),
               '--sequences', cell['sequence'], '--protocols', '--fps', str(args['fps']), '--native-fps', str(args['native_fps']),
               '--contrast', str(args['contrast']), '--roi', *[str(v) for v in cell['roi']],
               '--direct-name', 'street_event_gs_repro', '--direct-tolerances-us', *[str(v) for v in cell['tolerances_us']],
               '--tides-variants', *cell['tides_variants']]
        if args.get('observation_support'):
            cmd.append('--observation-support')
        with open(cell_dir / 'log.txt', 'w') as f:
            rc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=os.environ.copy()).returncode
        if rc:
            raise RuntimeError(f'compare_real_simulators exit {rc}')
        return dict(run=str(cell_dir / 'run'), r6_run=str(r6 / 'run'))
    return work


# --------------------------------------------------------------- fidelity ----
def _load_npz(f):
    with np.load(f) as z:
        return {k: z[k] for k in 'xytp'}


def fidelity_cell(cfg, cell):
    from evroot.evaluation.fast_matching import match_scores, polarity_flip_fraction
    seq = cell['sequence']
    runs = [ROOT / cell['r6_cell'] / 'run' / seq, ROOT / cfg['output_root'] / 'compare' / cell['key'] / 'run' / seq]
    files = {}
    for d in runs:
        for f in sorted(d.glob('*.npz')):
            if f.stem.startswith('input_'):
                continue                       # frame inputs written for ESIM/v2e, not event streams
            with np.load(f) as z:
                if not {'x', 'y', 't', 'p'} <= set(z.files):
                    continue
            files.setdefault(f.stem, f)
    refs = {'dense4k': files.get('rgb_float'), 'direct': files.get('street_event_gs')}
    if refs['dense4k'] is None or refs['direct'] is None:
        raise FileNotFoundError(f'{cell["key"]}: saved round-6 predictions missing')
    R = {k: _load_npz(v) for k, v in refs.items()}
    real = _real_events(cfg, cell)
    out = dict(real=dict(n=int(len(real['t'])), flip_2ms=polarity_flip_fraction(real)), methods={})
    for name, f in files.items():
        ev = _load_npz(f); row = dict(n=int(len(ev['t'])), count_ratio_real=len(ev['t']) / max(len(real['t']), 1),
                                      flip_2ms=polarity_flip_fraction(ev))
        for rn, rv in R.items():
            for tol in cfg['fidelity_tolerances_ms']:
                m = match_scores(ev, rv, tol * 1e-3)
                row[f'vs_{rn}@{tol:g}ms'] = dict(precision=m['precision'], recall=m['recall'], f1=m['f1'])
            row[f'count_ratio_{rn}'] = len(ev['t']) / max(len(rv['t']), 1)
        out['methods'][name] = row
    return out


def _real_events(cfg, cell):
    import torch
    from evroot.io.m3ed import read_events
    from evroot.io.m3ed_windows import load_manifest
    r6 = ROOT / cell['r6_cell']
    cc = yaml.safe_load((r6 / 'compare_config.yaml').read_text())['real_event_benchmark']
    ckpt = Path(cc['scene_checkpoints'][cell['sequence']][cell['window']])
    meta = torch.load(ckpt, map_location='cpu', weights_only=True)['temporal']['metadata']
    m = load_manifest(cell['sequence']); w = next(x for x in m['windows'] if x['id'] == cell['window'])
    o = m['origin_us']; raw = Path(meta['event_supervision']['raw_source']['path'])
    ev = read_events(raw, o + round(w['start_s'] * 1e6), o + round(w['end_s'] * 1e6), origin_us=o, roi=tuple(cell['roi']))
    return {k: getattr(ev, k).numpy() for k in 'xytp'}


def stage_fidelity(cfg, a):
    cells = shard(r6_cells(cfg), a.shard_index, a.shard_count)
    out = ROOT / cfg['output_root'] / 'fidelity'; out.mkdir(parents=True, exist_ok=True)
    for c in cells:
        f = out / f'{c["key"]}.json'
        if f.is_file():
            continue
        if not (ROOT / cfg['output_root'] / 'compare' / c['key'] / 'result.json').is_file():
            print(f'[wait] {c["key"]}: round-7 compare not done; fidelity uses round-6 rows only for now', flush=True)
        r = fidelity_cell(cfg, c)
        write_json(f, dict(cell=c, **r)); print(f'[fidelity] {c["key"]}: {len(r["methods"])} methods', flush=True)


def stage_summary(cfg, a):
    root = ROOT / cfg['output_root']; lines = [f'# M3ED round 7 ({cfg["protocol_version"]})', '']
    runs = []
    for c in r6_cells(cfg):
        runs.append(str(ROOT / c['r6_cell'] / 'run'))
        p = root / 'compare' / c['key'] / 'result.json'
        if p.is_file() and json.loads(p.read_text()).get('status') == 'complete':
            runs.append(str(root / 'compare' / c['key'] / 'run'))
    n7 = sum(1 for r in runs if r.startswith(str(root)))
    lines += [f'round-6 runs {len(runs) - n7}, round-7 runs {n7} (expected {len(r6_cells(cfg))})', '']
    subprocess.run([sys.executable, str(ROOT / 'experiments/scripts/aggregate_m3ed_r5.py'), '--runs', *runs,
                    '--output', str(root / 'summary_full.md')], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    # determinism: repro vs round-6 direct
    d = json.loads((root / 'summary_full.json').read_text())['rows']
    by = {}
    for r in d:
        by.setdefault((r['sequence'], r['window'], r['phase_seed']), {})[r['method']] = r['metrics']
    diffs = [abs(v['street_event_gs']['voxel_grid']['cosine'] - v['street_event_gs_repro']['voxel_grid']['cosine'])
             for v in by.values() if 'street_event_gs' in v and 'street_event_gs_repro' in v]
    cnt = [abs(v['street_event_gs']['prediction_events'] - v['street_event_gs_repro']['prediction_events'])
           for v in by.values() if 'street_event_gs' in v and 'street_event_gs_repro' in v]
    lines += [f'Determinism (round-7 rerun of the direct method vs round 6): {len(diffs)} cells, '
              f'max |d voxel cosine| {max(diffs) if diffs else float("nan"):.3g}, max |d events| {max(cnt) if cnt else "n/a"}', '']
    # fidelity table
    fid = [json.loads(p.read_text()) for p in sorted((root / 'fidelity').glob('*.json'))]
    if fid:
        keys = sorted({k for f in fid for m in f['methods'].values() for k in m if k.startswith('vs_')})
        names = sorted({m for f in fid for m in f['methods']})
        lines += ['## Scene fidelity (median over cells; references are predictions on the SAME scene)', '',
                  f'{len(fid)} cells. real events: median flip_2ms {np.median([f["real"]["flip_2ms"] for f in fid]):.4f}', '',
                  '| method | count/real | count/dense4k | flip<2ms | ' + ' | '.join(f'{k} F1' for k in keys) + ' |',
                  '|' + '---|' * (4 + len(keys))]
        for n in names:
            rows = [f['methods'][n] for f in fid if n in f['methods']]
            med = lambda g: float(np.nanmedian([g(r) for r in rows]))
            lines.append(f'| {n} | {med(lambda r: r["count_ratio_real"]):.3f} | {med(lambda r: r["count_ratio_dense4k"]):.3f} | '
                         f'{med(lambda r: r["flip_2ms"]):.4f} | ' + ' | '.join(f'{med(lambda r, k=k: r[k]["f1"]):.4f}' for k in keys) + ' |')
    (root / 'summary_r7.md').write_text('\n'.join(lines) + '\n'); print('\n'.join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=('compare', 'fidelity', 'summary'))
    ap.add_argument('--config', type=Path, default=CONFIG)
    add_common_args(ap)
    a = ap.parse_args(); cfg = load(a.config)
    if a.stage == 'summary':
        stage_summary(cfg, a); return 0
    if a.stage == 'fidelity':
        stage_fidelity(cfg, a); return 0
    cells = shard(r6_cells(cfg), a.shard_index, a.shard_count)
    if a.dry_run:
        print('\n'.join(c['key'] for c in cells)); print(len(cells), 'cells'); return 0
    git = require_clean(a.allow_dirty)
    files = [Path(a.config), ROOT / cfg['base_config'], ROOT / cfg['_base']['method_config'], ROOT / 'experiments/configs/paper_r6/tides.yaml']
    from experiments.scripts.paper_r6.tides_bridge import tides_settings
    troot, _, _ = tides_settings(); files += sorted(troot.glob('tides_sim/*.py')) + [troot / 'tides_run.py']
    return run_cells(cells, ROOT / cfg['output_root'] / 'compare', worker(cfg), files=files, git=git, retry_failed=a.retry_failed)


if __name__ == '__main__':
    raise SystemExit(main())
