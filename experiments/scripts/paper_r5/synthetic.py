#!/usr/bin/env python3
"""Round-5 formal synthetic experiments (PandaSet, shared 3DGS signal).

Subcommands (each resumable, shardable, one writer per cell):
  main      numerical matrix: scenes x windows x motion modes x resolutions.
            Methods: direct (inference_r5), RGB float frames on GPU, fixed-step
            Hermite, ESIM / v2e through their published APIs with FLOAT frames
            (experiments/scripts/run_float_native.py; never the 8-bit image path).
            Reference: independent-projection dense float oracle at
            ``reference_dt`` with a half-step phase shift.  F1 at 5/10/31.25/62.5 us.
  frontier  quality-time frontier; warm-up + interleaved repeats. Run ALONE on
            its GPU (records other compute processes it sees).
  ablation  fixed development/validation scenes; event_time switches turned off one at a time.
  summary   tables for all three (refuses to label incomplete outputs as final).

Example:
  python experiments/scripts/paper_r5/synthetic.py main --shard-index 0 --shard-count 4
  python experiments/scripts/paper_r5/synthetic.py summary
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from experiments.scripts.paper_r5.common import (add_common_args, configure_inference_env, environment_report,  # noqa: E402
                                     gpu_busy_report, require_clean, run_cells, shard, write_json)

CONFIG = ROOT / 'experiments/configs/paper_r5/synthetic.yaml'


def load(path):
    cfg = yaml.safe_load(Path(path).read_text())
    inference = yaml.safe_load((ROOT / cfg['inference_config']).read_text())
    return cfg, inference


def manifest_windows(sid):
    m = yaml.safe_load((ROOT / 'experiments/configs/benchmark_manifest.yaml').read_text())
    return {w['id']: w for w in m['scenes'][sid]['windows']}


def make_cells(cfg, exp):
    e = cfg[exp]; cells = []
    for res in e['resolutions']:
        W, H = (int(v) for v in res.split('x'))
        for sid in [str(s).zfill(3) for s in e['scenes']]:
            wins = manifest_windows(sid)
            for wid in e['windows']:
                start = float(wins[wid]['start']); dur = float(e.get('duration') or wins[wid]['duration'])
                for mode in e['modes']:
                    cells.append(dict(exp=exp, key=f'{sid}_{wid}_{mode}_{W}x{H}', scene=sid, window=wid, mode=mode,
                                      width=W, height=H, start=start, duration=dur,
                                      reference_dt=float(cfg['reference']['dt']), reference_phase=float(cfg['reference']['phase']),
                                      tolerances=[float(t) for t in cfg['tolerances']],
                                      variants=e.get('variants'), presets=e.get('presets'), repeats=e.get('repeats', 1),
                                      **({'reference_from': e['reference_from']} if e.get('reference_from') else {})))
    return cells


def _events_cpu(ev):
    from evroot.sensor.event_state import EventBatch
    return EventBatch(**{k: getattr(ev, k).detach().cpu() for k in ('x', 'y', 't', 'p')})


def _reference(cell, cell_dir, scene, inference):
    import experiments.scripts.validate_inference as vi
    path = cell_dir / 'reference.npz'
    if path.is_file():
        return vi.load_events(path)
    src = cell.get('reference_from')
    if src:   # reuse the identical reference of an earlier protocol (same scene/window/mode/resolution/dt/phase)
        old = ROOT / src / cell['key']
        meta = json.loads((old / 'reference.json').read_text()) if (old / 'reference.json').is_file() else {}
        if (old / 'reference.npz').is_file() and meta.get('dt') == cell['reference_dt'] and meta.get('phase_fraction') == cell['reference_phase']:
            import shutil
            shutil.copy2(old / 'reference.npz', path)
            write_json(cell_dir / 'reference.json', dict(meta, reused_from=str(old)))
            return vi.load_events(path)
        raise FileNotFoundError(f'reference to reuse not found or incompatible: {old}')
    c = inference['event_time']; eps = inference['renderer']['luminance_epsilon']
    t0 = time.time()
    ref = vi.oracle(scene, cell['start'], cell['start'] + cell['duration'], cell['reference_dt'], c['contrast_positive'],
                    c['contrast_negative'], eps, cell['reference_phase'], independent_projection=True)
    vi.save_events(path, ref)
    write_json(cell_dir / 'reference.json', dict(dt=cell['reference_dt'], phase_fraction=cell['reference_phase'],
               projection='independent_torch_projection_and_RGB_compositor', events=len(ref), wall_s=time.time() - t0))
    return ref


def _metrics(pred, ref, tolerances):
    from evroot.evaluation.event_matching import match_events
    out = {}
    for t in tolerances:
        m = match_events(pred, ref, time_tolerance=t, protocol='maximum_v2')
        out[f'{t:g}'] = {k: m[k] for k in ('f1', 'precision', 'recall') if k in m}
    return out


def _settings_for(variant, inference):
    """Map a variant name to (validate_inference variant, settings)."""
    s = copy.deepcopy(inference)
    if variant.startswith('direct'):
        # direct or direct_tol<us>
        if '_tol' in variant:
            s['event_time']['time_error_tolerance'] = float(variant.split('_tol')[1]) * 1e-6
            s['event_time']['visibility_bracket_dt'] = min(s['event_time']['visibility_bracket_dt'],
                                                           s['event_time']['time_error_tolerance'])
        return 'event_time', s
    if variant.startswith('rgb_'):
        return 'rgb_gpu_' + variant.split('_')[1], s
    if variant.startswith('hermite_'):
        return 'fixed_hermite_' + variant.split('_')[1], s
    raise ValueError(variant)


def _float_native(method, fps, scene, cell, cell_dir, inference, hdr=False):
    """ESIM / v2e via the published API on float log frames from the shared signal."""
    import torch
    from evroot.evaluation.dense_frame_oracle import rgb_to_log_luminance
    from evroot.evaluation.time_grid import regular_time_grid
    from evroot.renderer.gsplat_primal_backend import GsplatPrimalBackend
    from evroot.renderer.scene_primal_session import ScenePrimalRenderSession
    from experiments.scripts.compare_real_simulators import native
    eps = float(inference['renderer']['luminance_epsilon']); C = inference['event_time']
    if abs(C['contrast_positive'] - C['contrast_negative']) > 0:
        raise ValueError('float-native wrapper assumes symmetric contrast')
    start, end = cell['start'], cell['start'] + cell['duration']
    times = regular_time_grid(start, end, 1.0 / fps)
    session = ScenePrimalRenderSession(scene, GsplatPrimalBackend(near_plane=.1, require_cuda=True))
    t0 = time.perf_counter()
    logs = torch.stack([rgb_to_log_luminance(session(float(t)).rgb, eps=eps).cpu() for t in times])
    render_s = time.perf_counter() - t0
    residual = np.zeros(logs.shape[1:], np.float64)          # reference starts at the first frame, like the oracle
    t0 = time.perf_counter()
    ev = native(method, cell_dir, f'{fps:g}', logs, times, residual, float(C['contrast_positive']), eps, hdr=hdr)
    return ev, dict(wall_seconds=render_s + time.perf_counter() - t0, render_wall_s=render_s,
                    frames=int(len(times)), api='published API, float frames', total_Q=None)


def _run_variant(variant, scene, cell, cell_dir, inference):
    import experiments.scripts.validate_inference as vi
    if variant.startswith(('esim_', 'v2e_', 'v2ehdr_')):
        method, fps = variant.split('_')
        hdr = method == 'v2ehdr'
        return _float_native('v2e' if hdr else method, float(fps), scene, cell, cell_dir, inference, hdr=hdr)
    from experiments.scripts.paper_r6.tides_bridge import is_tides, run_tides
    if is_tides(variant):
        r = inference['renderer']; c = inference['event_time']
        recipe = dict(kind='synthetic', scene=cell['scene'], mode=cell['mode'], start=cell['start'], duration=cell['duration'],
                      width=cell['width'], height=cell['height'])
        session = dict(near_plane=r['near_plane'], luminance_epsilon=r['luminance_epsilon'], tile_size=c['tile_size'],
                       compile_projection=r.get('compile_projection', False))
        ev, diag = run_tides(variant, recipe, session, cell['start'], cell['start'] + cell['duration'],
                             c['contrast_positive'], c['contrast_negative'], cell_dir / 'tides')
        from evroot.sensor.event_state import EventBatch
        import torch
        batch = EventBatch(**{k: torch.from_numpy(np.asarray(ev[k])) for k in 'xytp'})
        return batch, dict(wall_seconds=diag['wall_seconds'], total_Q=diag['total_Q'], queries=diag['queries'],
                           min_dt=diag['min_dt'], subprocess_wall_s=diag['subprocess_wall_s'])
    v, s = _settings_for(variant, inference)
    ev, state, diag = vi.run(scene, cell['start'], cell['start'] + cell['duration'], v, s)
    keep = ('wall_seconds', 'total_Q', 'p95_total_Q', 'n_quality_unresolved_pixels', 'peak_allocated_bytes',
            'renderer_setup_wall_s', 'n_precision_condition_pixels', 'rgb_frames')
    return ev, {k: (float(diag[k]) if isinstance(diag.get(k), (int, float)) else diag.get(k)) for k in keep if k in diag}


def worker_main(inference):
    def work(cell, cell_dir):
        import experiments.scripts.validate_inference as vi
        scene = vi.build_scene(ROOT, cell['scene'], cell['mode'], cell['start'], cell['duration'],
                               cell['width'], cell['height'], full_scene=True)
        ref = _events_cpu(_reference(cell, cell_dir, scene, inference))
        rows = {}
        for variant in cell['variants']:
            try:
                ev, diag = _run_variant(variant, scene, cell, cell_dir, inference)
                pred = _events_cpu(ev); vi.save_events(cell_dir / f'{variant}.npz', pred)
                rows[variant] = dict(status='complete', n=len(pred), n_ref=len(ref),
                                     f1=_metrics(pred, ref, cell['tolerances']), diagnostics=diag)
                print(f'  {variant}: n={len(pred)}/{len(ref)} F1@5us={rows[variant]["f1"]["5e-06"]["f1"]:.6f} '
                      f'wall={diag.get("wall_seconds", float("nan")):.2f}s', flush=True)
            except Exception as e:  # noqa: BLE001  (a failed method is a result, kept with its error)
                import traceback
                rows[variant] = dict(status='failed', error=repr(e), traceback=traceback.format_exc())
                print(f'  {variant}: FAILED {e!r}', flush=True)
        return dict(rows=rows, n_ref=len(ref), environment=environment_report())
    return work


def worker_frontier(inference):
    def work(cell, cell_dir):
        import experiments.scripts.validate_inference as vi
        scene = vi.build_scene(ROOT, cell['scene'], cell['mode'], cell['start'], cell['duration'],
                               cell['width'], cell['height'], full_scene=True)
        ref = _events_cpu(_reference(cell, cell_dir, scene, inference))
        busy = gpu_busy_report()
        variants = cell['variants']
        for v in variants:                                    # warm-up (kernels, compilation, caches)
            _run_variant(v, scene, cell, cell_dir, inference) if not v.startswith(('esim_', 'v2e_', 'v2ehdr_')) else None
        rows = {v: dict(walls=[], status='complete') for v in variants}
        for r in range(cell['repeats']):                      # interleaved, rotated order
            order = variants[r % len(variants):] + variants[:r % len(variants)]
            for v in order:
                try:
                    ev, diag = _run_variant(v, scene, cell, cell_dir, inference)
                    rows[v]['walls'].append(float(diag['wall_seconds']))
                    if 'f1' not in rows[v]:
                        pred = _events_cpu(ev)
                        rows[v].update(n=len(pred), f1=_metrics(pred, ref, cell['tolerances']), Q=diag.get('total_Q'),
                                       unresolved=diag.get('n_quality_unresolved_pixels'))
                except Exception as e:  # noqa: BLE001
                    rows[v].update(status='failed', error=repr(e))
        for v in rows:
            if rows[v]['walls']:
                rows[v]['wall_median'] = float(np.median(rows[v]['walls']))
        return dict(rows=rows, n_ref=len(ref), gpu_processes_seen=busy, environment=environment_report())
    return work


ABLATIONS = {
    'full': {},
    'no_visibility_time_gate': dict(visibility_time_gate=False),
    'no_visibility': dict(visibility_aware=False, visibility_time_gate=False),
    'no_quarter_probe': dict(quarter_probe=False),
    'no_sparse_queries': dict(sparse_queries=False),
    'no_precision_fallback': dict(precision_fallback=False, precision_condition_guard=False),
    'no_precision_condition_guard': dict(precision_condition_guard=False),
    'tile16': dict(tile_size=16),
}


def worker_ablation(inference):
    def work(cell, cell_dir):
        import experiments.scripts.validate_inference as vi
        scene = vi.build_scene(ROOT, cell['scene'], cell['mode'], cell['start'], cell['duration'],
                               cell['width'], cell['height'], full_scene=True)
        ref = _events_cpu(_reference(cell, cell_dir, scene, inference))
        rows = {}
        for preset in cell['presets']:
            s = copy.deepcopy(inference); s['event_time'].update(ABLATIONS[preset])
            try:
                ev, state, diag = vi.run(scene, cell['start'], cell['start'] + cell['duration'], 'event_time', s)
                pred = _events_cpu(ev); vi.save_events(cell_dir / f'{preset}.npz', pred)
                rows[preset] = dict(status='complete', n=len(pred), f1=_metrics(pred, ref, cell['tolerances']),
                                    wall=float(diag['wall_seconds']), Q=float(diag['total_Q']),
                                    unresolved=diag.get('n_quality_unresolved_pixels'))
            except Exception as e:  # noqa: BLE001  e.g. unresolved pixels when a safeguard is removed
                rows[preset] = dict(status='failed', error=repr(e))
            print(f'  {preset}: {rows[preset].get("status")} {rows[preset].get("f1", {}).get("5e-06", "")}', flush=True)
        return dict(rows=rows, n_ref=len(ref), environment=environment_report())
    return work


MIN_REF_EVENTS = 500   # pre-registered in configs/method_revised.yaml (attribution.min_oracle_events)


def _tp_fp_fn(row, t):
    m = row['f1'][t]; nref = int(row.get('n_ref', 0)); n = int(row.get('n', 0))
    tp = round(m.get('recall', 1.0 if nref == 0 else 0.0) * nref)
    return tp, n - tp, nref - tp


def summary(cfg, out_root):
    """Three aggregations, all reported (none is selected after seeing results):
       event-level  : TP/FP/FN pooled over all cells (standard for event matching; primary),
       macro>=500   : mean cell F1 over cells with >= 500 reference events (pre-registered rule),
       macro-all    : mean cell F1 over all cells (cells with 0 reference events count as F1=1).
    Rows from earlier protocols listed in cfg['summary_merge'] (same cells, other variants) are merged."""
    lines = [f'# Synthetic results ({cfg.get("protocol_version", "")})', '',
             'Columns: event-level F1 (pooled TP/FP/FN; primary), macro F1 over cells with >=500 reference events, '
             'macro F1 over all cells; median wall time and Q over cells.', '']
    report = {}
    for exp in ('main', 'frontier', 'ablation'):
        roots = [(out_root / exp, True)] + [(ROOT / m['root'], False) for m in cfg.get('summary_merge', []) if m['exp'] == exp]
        cells = {}
        expected = len(make_cells(cfg, exp)) if exp in cfg else 0
        own = []
        for root, is_own in roots:
            for p in sorted(root.glob('*/result.json')):
                if '.' in p.parent.name:
                    continue
                r = json.loads(p.read_text())
                if is_own: own.append(r)
                if r['status'] != 'complete':
                    continue
                c = cells.setdefault(r['cell']['key'], dict(cell=r['cell'], rows={}, formal=True))
                for row in r['rows'].values():       # frontier/ablation store n_ref once per cell
                    if 'n_ref' not in row and 'n_ref' in r: row['n_ref'] = r['n_ref']
                c['rows'].update(r['rows']); c['formal'] &= bool(r.get('git', {}).get('formal', False))
        if not cells:
            continue
        complete = sum(r['status'] == 'complete' for r in own)
        formal = all(c['formal'] for c in cells.values())
        state = 'FINAL' if (expected == 0 or complete == expected) and formal else 'INCOMPLETE'
        lines += [f'## {exp}: own cells {complete}/{expected} complete, merged cells {len(cells)}, formal={formal} -> {state}', '']
        tols = [f'{t:g}' for t in cfg['tolerances']]
        by = {}
        for key, c in cells.items():
            rk = f'{c["cell"]["width"]}x{c["cell"]["height"]}'
            for v, row in c['rows'].items():
                by.setdefault((rk, v), []).append(row)
        lines += ['| res | method | cells ok/failed | ' + ' | '.join(f'F1@{t} event' for t in tols) +
                  ' | F1@5e-06 macro>=500 | F1@5e-06 macro-all | median wall s | median Q |', '|' + '---|' * (7 + len(tols))]
        for (rk, v), rows in sorted(by.items()):
            ok = [x for x in rows if x.get('status') == 'complete' and 'f1' in x]
            ev = []
            for t in tols:
                tp = fp = fn = 0
                for x in ok:
                    a, b, c_ = _tp_fp_fn(x, t); tp += a; fp += b; fn += c_
                ev.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float('nan'))
            t5 = tols[0]
            big = [x['f1'][t5]['f1'] for x in ok if int(x.get('n_ref', MIN_REF_EVENTS)) >= MIN_REF_EVENTS]
            allc = [x['f1'][t5]['f1'] for x in ok]
            wall = [x.get('wall_median', x.get('wall', x.get('diagnostics', {}).get('wall_seconds'))) for x in ok]
            q = [x.get('Q', x.get('diagnostics', {}).get('total_Q')) for x in ok]
            wall = [w for w in wall if w is not None]; q = [z for z in q if z is not None]
            report[f'{exp}/{rk}/{v}'] = dict(cells_ok=len(ok), cells_failed=len(rows) - len(ok),
                                             f1_event={t: f for t, f in zip(tols, ev)},
                                             f1_macro_min500=float(np.mean(big)) if big else None, cells_min500=len(big),
                                             f1_macro_all=float(np.mean(allc)) if allc else None,
                                             wall_median=float(np.median(wall)) if wall else None,
                                             Q_median=float(np.median(q)) if q else None)
            lines.append(f'| {rk} | {v} | {len(ok)}/{len(rows) - len(ok)} | ' + ' | '.join(f'{x:.5f}' for x in ev) +
                         f' | {np.mean(big) if big else float("nan"):.5f} ({len(big)}) | {np.mean(allc) if allc else float("nan"):.5f}'
                         f' | {np.median(wall) if wall else float("nan"):.3f} | {np.median(q) if q else float("nan"):.3f} |')
        lines.append('')
    text = '\n'.join(lines)
    (out_root).mkdir(parents=True, exist_ok=True)
    (out_root / 'summary.md').write_text(text + '\n'); write_json(out_root / 'summary.json', report)
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=('main', 'frontier', 'ablation', 'summary'))
    ap.add_argument('--config', type=Path, default=CONFIG)
    add_common_args(ap)
    a = ap.parse_args()
    cfg, inference = load(a.config)
    out_root = ROOT / cfg['output_root']
    if a.stage == 'summary':
        return summary(cfg, out_root) or 0
    cells = shard(make_cells(cfg, a.stage), a.shard_index, a.shard_count)
    if a.dry_run:
        print('\n'.join(c['key'] for c in cells)); print(len(cells), 'cells'); return 0
    git = require_clean(a.allow_dirty)
    import torch
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '2')))
    configure_inference_env(inference)
    worker = dict(main=worker_main, frontier=worker_frontier, ablation=worker_ablation)[a.stage](inference)
    return run_cells(cells, out_root / a.stage, worker, files=cell_files(a.config, cfg), git=git, retry_failed=a.retry_failed)


def cell_files(config_path, cfg):
    """Signature files of one cell (independent of the shard layout)."""
    base = [Path(config_path), ROOT / cfg['inference_config'], ROOT / 'experiments/configs/benchmark_manifest.yaml']
    return lambda cell: base + [ROOT / f'data/checkpoints/pandaset/{cell["scene"]}/model.pth']


if __name__ == '__main__':
    raise SystemExit(main())
