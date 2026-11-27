#!/usr/bin/env python3
"""Aggregate compare_real_simulators.py outputs over phase seeds and windows.

Timing-structure metrics are recomputed from the frozen saved predictions with
the current evroot.evaluation.timing_structure (e.g. after the degenerate
inverse-Gaussian fix); every other metric is taken from summary.json.
Usage: aggregate_m3ed_r5.py --runs <compare output dirs> --output <summary.md>
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import yaml


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runs', nargs='+', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--config-pattern', default=None, help='legacy: yaml pattern with {window}; default reads run_config.yaml saved next to each run')
    a = ap.parse_args()
    from evroot.evaluation.timing_structure import timing_structure
    from evroot.io.m3ed import read_events
    from evroot.sensor.event_state import EventBatch
    rows = []
    for run in a.runs:
        f = run / 'summary.json'
        if not f.is_file(): print('missing', f); continue
        s = json.loads(f.read_text())['rows']
        if not s: continue
        r0 = s[0]; seq, window = r0['sequence'], r0['window']
        cfg_path = run / 'run_config.yaml'
        if not cfg_path.is_file():
            if a.config_pattern is None: raise FileNotFoundError(f'{cfg_path} missing and no --config-pattern given')
            cfg_path = ROOT / a.config_pattern.format(window=window)
        full_cfg = yaml.safe_load(cfg_path.read_text()); cfg = full_cfg['real_event_benchmark']
        roi_preset = full_cfg.get('roi_preset', 'default')
        roi = tuple(r0.get('roi') or cfg['native_roi']); W, H = roi[2:]
        ckpt = Path(cfg['scene_checkpoints'][seq][window])
        meta = torch.load(ckpt, map_location='cpu', weights_only=True)['temporal']['metadata']
        from evroot.io.m3ed_windows import load_manifest
        manifest = load_manifest(seq)
        w = next(x for x in manifest['windows'] if x['id'] == window); start, end = w['start_s'], w['end_s']
        origin = manifest['origin_us']; raw = Path(meta['event_supervision']['raw_source']['path'])
        target = read_events(raw, origin + round(start * 1e6), origin + round(end * 1e6), origin_us=origin, roi=roi)
        for r in s:
            npz = run / seq / f'{r["method"].replace("@", "_")}.npz'
            if npz.is_file():
                with np.load(npz) as z:
                    ev = EventBatch(**{k: torch.from_numpy(z[k]) for k in ('x', 'y', 't', 'p')})
                r['metrics']['timing_structure'] = timing_structure(ev, target, width=W, height=H, start=start, end=end,
                                                                    motion_px_per_s=r.get('motion_px_per_s'))
            r['roi_preset'] = roi_preset
            rows.append(r)
    keys = [('voxel_grid', 'cosine'), ('count_map', 'cosine'), ('time_surface', 'cosine'), ('event_count_relative_error', None),
            ('positive_ratio_absolute_error', None), ('timing_structure', 'chamfer_xyt'), ('timing_structure', 'chamfer_motion'),
            ('timing_structure', 'ig_nll_robust'), ('timing_structure', 'log_isi_w1'), ('timing_structure', 'same_ts_error'),
            ('timing_structure', 'isi_spike_error'), ('timing_structure', 'fano_log_error'), ('timing_structure', 'ig_nll_ms')]
    for r in rows:   # distances to the sensor's own statistics (closer is better)
        ts = r['metrics']['timing_structure']
        ts['same_ts_error'] = abs(ts['same_ts_fraction'] - ts['same_ts_fraction_reference'])
        ts['isi_spike_error'] = abs(ts['isi_spike_ratio'] - ts['isi_spike_ratio_reference'])
    def get(m, k):
        v = m.get(k[0]);
        if k[1] is not None: v = v.get(k[1]) if isinstance(v, dict) else None
        return float(v) if v is not None else float('nan')
    out = {}; lines = []
    groups = []
    for r in rows:
        g = (r['sequence'], r['window'], r.get('roi_preset', 'default'))
        if g not in groups: groups.append(g)
    for g in sorted(groups):
        lines += [f'\n### {g[0]} / {g[1]} / ROI {g[2]}\n', '| method | n | ' + ' | '.join(f'{k[0]}.{k[1]}' if k[1] else k[0] for k in keys) + ' |',
                  '|' + '---|' * (2 + len(keys))]
        sel = [r for r in rows if (r['sequence'], r['window'], r.get('roi_preset', 'default')) == g]
        methods = []
        for r in sel:
            if r['method'] not in methods: methods.append(r['method'])
        for m in methods:
            rs = [r for r in sel if r['method'] == m]
            vals = [np.array([get(r['metrics'], k) for r in rs]) for k in keys]
            out['/'.join(g) + f'/{m}'] = dict(n=len(rs), seeds=sorted(r.get('phase_seed') for r in rs),
                **{f'{k[0]}.{k[1]}': (float(np.nanmedian(v)) if np.isfinite(v).any() else float('nan')) for k, v in zip(keys, vals)})
            lines.append(f'| {m} | {len(rs)} | ' + ' | '.join(f'{np.nanmedian(v):.4g}' if np.isfinite(v).any() else 'nan' for v in vals) + ' |')
    lines += cross_window(rows, keys, get)
    text = '# M3ED real-event comparison (median over phase seeds; grouped by sequence/window/ROI)\n' + '\nProtocols: tides10x = 10x camera rate (250 Hz, TIDES query schedule; round-6 main table); dense = 4 kHz float frames (strong numerical baseline); budget = frame count equal to the direct method full-frame-equivalent rendered area (NOT equal GPU time); native = 25 Hz camera-rate video input (application setting).\n' + '\n'.join(lines) + '\n'
    a.output.write_text(text); a.output.with_suffix('.json').write_text(json.dumps(dict(rows=rows, median=out), indent=1, default=float))
    print(text)


HIGHER_IS_BETTER = {'voxel_grid.cosine', 'count_map.cosine', 'time_surface.cosine'}
REPORT_ONLY = {'timing_structure.ig_nll_ms'}        # legacy unbounded IG-NLL: shown, never ranked


def protocol_of(method):
    """street_event_gs and TIDES variants enter every protocol table (they have no frame rate);
    frame-driven baselines carry their protocol as @suffix (dense = no suffix)."""
    from experiments.scripts.paper_r6.tides_bridge import is_tides
    if method.startswith('street_event_gs') or is_tides(method.split('@')[0]):
        return None
    return method.split('@')[1] if '@' in method else 'dense'


def cross_window(rows, keys, get):
    """Main table per protocol: mean over (sequence, window) of the per-window median over seeds,
    plus the number of windows in which EvRoot is best (ties count for every tied method)."""
    out = ['', '## Cross-window tables (mean over windows of per-window seed medians; wins = windows where the method is best)', '']
    cells = sorted({(r['sequence'], r['window'], r.get('roi_preset', 'default')) for r in rows})
    protocols = sorted({protocol_of(r['method']) for r in rows} - {None}, key=lambda p: ['tides10x', 'native', 'budget', 'dense'].index(p) if p in ('tides10x', 'native', 'budget', 'dense') else 9)
    for roi in sorted({c[2] for c in cells}):
        for proto in protocols:
            methods = []
            for r in rows:
                if r.get('roi_preset', 'default') == roi and protocol_of(r['method']) in (None, proto) and r['method'] not in methods:
                    methods.append(r['method'])
            med = {}
            for c in cells:
                if c[2] != roi: continue
                for m in methods:
                    rs = [r for r in rows if (r['sequence'], r['window'], r.get('roi_preset', 'default')) == c and r['method'] == m]
                    if rs:
                        med[c, m] = {(f'{k[0]}.{k[1]}' if k[1] else k[0]): float(np.nanmedian([get(r['metrics'], k) for r in rs])) for k in keys}
            win_cells = [c for c in cells if c[2] == roi and all((c, m) in med for m in methods)]
            ks = [f'{k[0]}.{k[1]}' if k[1] else k[0] for k in keys]
            out += [f'\n### ROI {roi} / protocol {proto}: {len(win_cells)} windows with every method\n',
                    '| method | ' + ' | '.join(ks) + ' |', '|' + '---|' * (1 + len(ks))]
            wins = {m: {k: 0 for k in ks} for m in methods}
            for c in win_cells:
                for k in ks:
                    if k in REPORT_ONLY: continue
                    v = {m: med[c, m][k] for m in methods if np.isfinite(med[c, m][k])}
                    if not v: continue
                    best = max(v.values()) if k in HIGHER_IS_BETTER else min(v.values())
                    for m, x in v.items():
                        if x == best: wins[m][k] += 1
            for m in methods:
                vals = []
                for k in ks:
                    a = np.array([med[c, m][k] for c in win_cells]) if win_cells else np.array([np.nan])
                    mean = np.nanmean(a) if np.isfinite(a).any() else float('nan')
                    vals.append(f'{mean:.4g}' + ('' if k in REPORT_ONLY else f' ({wins[m][k]})'))
                out.append(f'| {m} | ' + ' | '.join(vals) + ' |')
    return out


if __name__ == '__main__': raise SystemExit(main())
