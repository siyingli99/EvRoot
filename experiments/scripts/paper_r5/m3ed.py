#!/usr/bin/env python3
"""Round-5 formal M3ED real-event experiment.

Stages (run in order; each resumable/shardable; one writer per cell):
  trajectories  shared IMU-refined event-camera trajectory per (sequence, window)
  refine        clip scenes: (sequence, window, ROI preset, static|dynamic), trained with the
                round-5 gap-safe options (event-observed detail seeds + gap-activity prior)
  select        STRICT pre-registered selection per (sequence, window, ROI): minimum independent
                selection loss among candidates passing the render-only gap gate.  If no
                candidate passes, the window is reported as a method failure (never repaired).
  compare       all simulators on the selected scene, for each phase seed:
                dense (4 kHz float frames, strong numerical baseline), budget (frame count =
                direct-method full-frame-equivalent rendered area; NOT equal GPU time),
                native (25 Hz camera-rate video input), DVS-Voltmeter (official 8-bit API).
  summary       per (sequence, window, ROI) tables (median over seeds) + gate/selection report.

Test events (each registered window and its +-100 ms neighbourhood) are read only
by `compare` after all predictions of that cell are frozen, and by `summary`.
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

import yaml  # noqa: E402

from experiments.scripts.paper_r5.common import (add_common_args, m3ed_raw_h5, require_clean, run_cells,  # noqa: E402
                                     shard, write_json)

CONFIG = ROOT / 'experiments/configs/paper_r5/m3ed.yaml'


def cfg_load(path):
    return yaml.safe_load(Path(path).read_text())


def out_root(cfg):
    return ROOT / cfg['output_root']


def _run(cmd, log):
    print('  $ ' + ' '.join(str(c) for c in cmd), flush=True)
    with open(log, 'w') as f:
        r = subprocess.run([str(c) for c in cmd], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=os.environ.copy())
    return r.returncode


def traj_dir(cfg, seq, win):
    return out_root(cfg) / 'trajectories' / f'{seq}_{win}' / 'trajectory'


def clip_dir(cfg, seq, win, roi, var):
    return out_root(cfg) / 'refine' / f'{seq}_{win}_{roi}_{var}' / 'clip'


def select_cell(cfg, seq, win, roi):
    return out_root(cfg) / 'select' / f'{seq}_{win}_{roi}'


# ------------------------------------------------------------------- cells ----
def cells_for(cfg, stage):
    seqs, wins = cfg['sequences'], cfg['windows']
    rois = cfg['roi_presets']
    if stage == 'trajectories':
        return [dict(stage=stage, key=f'{s}_{w}', sequence=s, window=w, args=cfg['trajectory_args']) for s in seqs for w in wins]
    if stage == 'refine':
        return [dict(stage=stage, key=f'{s}_{w}_{r}_{v}', sequence=s, window=w, roi_preset=r, roi=rois[r], variant=v,
                     args=cfg['refine_args'], variant_args=cfg['candidates'][v])
                for s in seqs for w in wins for r in rois for v in cfg['candidates']]
    if stage == 'select':
        return [dict(stage=stage, key=f'{s}_{w}_{r}', sequence=s, window=w, roi_preset=r, args=cfg['select_args'])
                for s in seqs for w in wins for r in rois]
    if stage == 'compare':
        return [dict(stage=stage, key=f'{s}_{w}_{r}_seed{k}', sequence=s, window=w, roi_preset=r, roi=rois[r], seed=k,
                     args=cfg['compare_args']) for s in seqs for w in wins for r in rois for k in cfg['phase_seeds']]
    raise ValueError(stage)


def _flags(d):
    out = []
    for k, v in d.items():
        f = '--' + k.replace('_', '-')
        if v is None or v is False:
            continue
        if v is True:
            out.append(f)
        elif isinstance(v, (list, tuple)):
            out += [f, *[str(x) for x in v]]
        else:
            out += [f, str(v)]
    return out


def worker(cfg, py):
    def work(cell, cell_dir):
        s, w = cell['sequence'], cell['window']
        raw = m3ed_raw_h5(s)
        if not raw.is_file():
            raise FileNotFoundError(f'raw M3ED H5 missing: {raw} (set experiments/configs/paper_r5/paths.yaml)')
        if cell['stage'] == 'trajectories':
            out = cell_dir / 'trajectory'
            rc = _run([py, ROOT / 'experiments/scripts/prepare_m3ed_imu.py', '--sequence', s, '--window', w, '--raw-file', raw,
                       '--output', out, *_flags(cell['args'])], cell_dir / 'log.txt')
            if rc: raise RuntimeError(f'prepare_m3ed_imu exit {rc}')
            return dict(trajectory=str(out))
        if cell['stage'] == 'refine':
            traj = traj_dir(cfg, s, w)
            if not (traj / 'manifest.json').is_file(): raise FileNotFoundError(f'run the trajectories stage first: {traj}')
            out = cell_dir / 'clip'
            args = dict(cell['args']) | dict(cell['variant_args'])
            rc = _run([py, ROOT / 'experiments/scripts/refine_m3ed_clip.py', '--sequence', s, '--window', w, '--raw-file', raw,
                       '--trajectory', traj, '--roi', *cell['roi'], '--output', out, *_flags(args)], cell_dir / 'log.txt')
            if rc: raise RuntimeError(f'refine_m3ed_clip exit {rc}')
            rep = json.loads((out / 'refinement.json').read_text())
            return dict(clip=str(out), best_step=rep['metadata'].get('best_step'))
        if cell['stage'] == 'select':
            cands = [clip_dir(cfg, s, w, cell['roi_preset'], v) for v in cfg['candidates']]
            missing = [str(c) for c in cands if not (c / 'refined.pt').is_file()]
            if missing: raise FileNotFoundError(f'refine stage incomplete: {missing}')
            out = cell_dir / 'selection.json'
            rc = _run([py, ROOT / 'experiments/scripts/select_m3ed_clip.py', '--candidates', *cands, '--output', out,
                       '--method-config', ROOT / cfg['method_config'], *_flags(cell['args'])], cell_dir / 'log.txt')
            sel = json.loads(out.read_text())
            if rc not in (0, 3): raise RuntimeError(f'select_m3ed_clip exit {rc}')
            return dict(selection_status=sel['status'], selected=sel['selected'],
                        gate={Path(c['directory']).parent.name: c.get('gap_plausibility', {}).get('ratio') for c in sel['candidates']})
        if cell['stage'] == 'compare':
            sres = select_cell(cfg, s, w, cell['roi_preset']) / 'result.json'
            if not sres.is_file(): raise FileNotFoundError(f'select stage incomplete: {sres}')
            sel = json.loads(sres.read_text())
            if sel.get('status') != 'complete': raise RuntimeError('selection cell failed')
            if sel['selection_status'] != 'selected':
                return dict(excluded=True, reason='no candidate passes the pre-registered gap gate (method failure)')
            run_cfg = dict(method_config=cfg['method_config'], roi_preset=cell['roi_preset'],
                           real_event_benchmark=dict(reconstruction_root='data/reconstructions/m3ed', reconstruction_step=30000,
                                                     native_roi=list(cell['roi']),
                                                     trajectories={s: {w: sel['selected']['trajectory']}},
                                                     scene_checkpoints={s: {w: sel['selected']['checkpoint']}}))
            cfg_path = cell_dir / 'compare_config.yaml'; cfg_path.write_text(yaml.safe_dump(run_cfg, sort_keys=False))
            out = cell_dir / 'run'
            rc = _run([py, ROOT / 'experiments/scripts/compare_real_simulators.py', '--config', cfg_path, '--output', out,
                       '--window', w, '--phase-seed', cell['seed'], '--sequences', s, *_flags(cell['args'])], cell_dir / 'log.txt')
            if rc: raise RuntimeError(f'compare_real_simulators exit {rc}')
            return dict(run=str(out), selected=sel['selected']['checkpoint'])
        raise ValueError(cell['stage'])
    return work


def summary(cfg):
    root = out_root(cfg); lines = [f'# M3ED summary ({cfg.get("protocol_version", "paper-r5-m3ed-v1")})', '']
    live = lambda d: '.failed_' not in d.parent.name          # archived failures are kept, not counted
    sel_rows = [json.loads(p.read_text()) for p in sorted((root / 'select').glob('*/result.json')) if live(p)]
    lines += ['## Selection (strict gate)', '', '| sequence/window/ROI | status | gate ratios (static, dynamic) | selected |', '|---|---|---|---|']
    for r in sel_rows:
        c = r['cell']
        sel = r.get('selected') or {}
        lines.append(f'| {c["sequence"]}/{c["window"]}/{c["roi_preset"]} | {r.get("selection_status", r["status"])} | '
                     f'{r.get("gate")} | {Path(sel.get("directory", "-")).parent.name if sel else "-"} |')
    cmp_rows = [json.loads(p.read_text()) for p in sorted((root / 'compare').glob('*/result.json')) if live(p)]
    expected = len(cells_for(cfg, 'compare'))
    excluded = [r['cell']['key'] for r in cmp_rows if r.get('excluded')]
    done = [r for r in cmp_rows if r['status'] == 'complete' and not r.get('excluded')]
    formal = all(r.get('git', {}).get('formal', False) for r in cmp_rows)
    lines += ['', f'## Comparison cells: {len(done)} complete, {len(excluded)} excluded by failed selection, '
                  f'{len(cmp_rows) - len(done) - len(excluded)} failed, {expected - len(cmp_rows)} missing; formal={formal}',
              f'State: {"FINAL" if len(cmp_rows) == expected and formal and len(done) + len(excluded) == expected else "INCOMPLETE"}', '']
    if excluded:
        lines += ['Excluded (reported as method failures, not dropped): ' + ', '.join(excluded), '']
    (root / 'summary_selection.md').write_text('\n'.join(lines) + '\n'); print('\n'.join(lines))
    for roi in cfg['roi_presets']:
        runs = [r['run'] for r in done if r['cell']['roi_preset'] == roi]
        if not runs: continue
        out = root / f'summary_{roi}.md'
        subprocess.run([sys.executable, str(ROOT / 'experiments/scripts/aggregate_m3ed_r5.py'), '--runs', *runs, '--output', str(out)], cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=('trajectories', 'refine', 'select', 'compare', 'summary'))
    ap.add_argument('--config', type=Path, default=CONFIG)
    add_common_args(ap)
    a = ap.parse_args(); cfg = cfg_load(a.config)
    if cfg.get('window_registry'):
        # Every stage (trajectories, refine exclusion intervals, compare, summary) sees the same windows.
        os.environ['EVENTGS_M3ED_WINDOW_REGISTRY'] = str((ROOT / cfg['window_registry']).resolve())
    for k, v in (cfg.get('renderer_env') or {}).items():      # e.g. explicit full-resolution memory budgets
        os.environ[str(k)] = str(v)
    if a.stage == 'summary':
        summary(cfg); return 0
    cells = shard(cells_for(cfg, a.stage), a.shard_index, a.shard_count)
    if a.dry_run:
        print('\n'.join(c['key'] for c in cells)); print(len(cells), 'cells'); return 0
    git = require_clean(a.allow_dirty)
    return run_cells(cells, out_root(cfg) / a.stage, worker(cfg, sys.executable), files=cell_files(a.config, cfg),
                     git=git, retry_failed=a.retry_failed)


def cell_files(config_path, cfg):
    files = [Path(config_path), ROOT / cfg['method_config'], ROOT / 'experiments/configs/paper_r5/paths.yaml']
    if cfg.get('window_registry'):
        files.append(ROOT / cfg['window_registry'])
    if any(cfg.get('compare_args', {}).get('tides_variants') or []):
        files += [ROOT / 'experiments/configs/paper_r6/tides.yaml', ROOT / 'experiments/scripts/paper_r6/tides_bridge.py', ROOT / 'experiments/scripts/paper_r6/scenes.py']
    return files


if __name__ == '__main__':
    raise SystemExit(main())
