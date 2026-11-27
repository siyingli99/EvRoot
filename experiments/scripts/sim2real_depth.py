#!/usr/bin/env python3
"""Sim-to-real event depth on M3ED (train on simulated events, select on simulated
validation segments, test on REAL events).

Splits (segment positions are pre-registered fractions in the config):
  train     simulated events, training sequences (penno, horse)
  val       simulated events, held-out segments of the training sequences
            (model selection = lowest validation SILog; never real data)
  dev_test  real Rittenhouse segments that were inspected during development
            (round-5 small test) -> reported separately as a development diagnostic
  test      real Rittenhouse segments never inspected; >= exclusion_s away from
            every registered event-quality window and from every dev_test segment

Stages (every stage is resumable; generate/train are shardable):
  prepare   LiDAR depth targets for all segments; real events for val/dev_test/test
            (and train/val for the `real_events_reference` run)
  generate  simulator events for train+val segments (one writer per segment)
  voxels    cache voxel grids per (simulator, split)
  train     one U-Net per (simulator, seed): checkpoints + resume, sim-domain validation,
            best-val checkpoint evaluated on test and dev_test
  repro     same voxels, same seed, trained twice -> reproducibility of the training pipeline
  summary   tables (test primary, dev_test separate, controls listed)

Controls (always trained): control_zero (all-zero input: depth prior only) and
control_shuffled (direct-method voxels with a fixed random spatial permutation:
same counts/timing, no spatial structure).  `real_events_reference` trains on real
penno/horse events: a real-data reference, not a theoretical upper bound.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from experiments.scripts.paper_r5.common import (CellLock, code_fingerprint, m3ed_pcd, m3ed_raw_h5, require_clean,  # noqa: E402
                                     shard, signature, write_json)

BASELINES = ('rgb_float', 'esim_float', 'v2e_float')
PROTOCOLS = ('dense', 'budget', 'native')
CONTROLS = ('control_zero', 'control_shuffled')
REAL_REF = 'real_events_reference'


def load_cfg(path):
    cfg = yaml.safe_load(Path(path).read_text())
    cfg['_path'] = str(path)
    cfg['root'] = ROOT / cfg['root']
    return cfg


def simulators(cfg, with_controls=True):
    sims = ['street_event_gs']
    for p in cfg.get('protocols', PROTOCOLS):
        for b in cfg.get('baselines', BASELINES):
            sims.append(b if p == 'dense' else f'{b}@{p}')
    if cfg.get('voltmeter', True):
        sims.append('dvs_voltmeter')
    if with_controls:
        sims += list(CONTROLS)
        if cfg.get('real_events_reference', True):
            sims.append(REAL_REF)
    return sims


def generated_simulators(cfg):
    return [s for s in simulators(cfg, with_controls=False)]


def fname(sim):
    return sim.replace('@', '_')


# --------------------------------------------------------------- planning ----
def _manifest(seq):
    return json.loads((ROOT / 'data/processed/m3ed' / seq / 'manifest.json').read_text())


def plan_segments(cfg):
    L = float(cfg['segment_s']); W = float(cfg['window_s']); ex = float(cfg.get('exclusion_s', 1.0))
    out = dict(train=[], val=[], dev_test=[], test=[]); skipped = []

    def seg(seq, f, split):
        m = _manifest(seq); lo, hi = m['common_coverage_us']
        s = (lo + f * (hi - lo) - m['origin_us']) * 1e-6
        return dict(sequence=seq, split=split, fraction=f, name=f'{seq}_{split}_{f:.4f}', start=s, end=s + L,
                    times=[s + k * W for k in range(1, int(round(L / W)) + 1)])

    def near_windows(sg):
        return any(sg['start'] < w['end_s'] + ex and sg['end'] > w['start_s'] - ex for w in _manifest(sg['sequence'])['windows'])

    for split, seqs, key in (('train', cfg['train_sequences'], 'train_fractions'), ('val', cfg['train_sequences'], 'val_fractions'),
                             ('dev_test', cfg['test_sequences'], 'dev_test_fractions'), ('test', cfg['test_sequences'], 'test_fractions')):
        for seq in seqs:
            for f in cfg[key]:
                sg = seg(seq, float(f), split)
                if near_windows(sg):
                    skipped.append((sg['name'], 'near registered event-quality window')); continue
                out[split].append(sg)
    # train/val must not overlap; test must stay away from dev_test
    def overlap(a, b, margin):
        return a['sequence'] == b['sequence'] and a['start'] < b['end'] + margin and a['end'] > b['start'] - margin
    out['val'] = [v for v in out['val'] if not any(overlap(v, t, W) for t in out['train']) or skipped.append((v['name'], 'overlaps train'))]
    out['test'] = [t for t in out['test'] if not any(overlap(t, d, ex) for d in out['dev_test']) or skipped.append((t['name'], 'near dev_test'))]
    return out, skipped


def plan(cfg):
    p = cfg['root'] / 'plan.json'
    if not p.is_file():
        raise SystemExit('run the prepare stage first')
    return json.loads(p.read_text())


# ---------------------------------------------------------------- prepare ----
def native_scene(cfg, seq):
    from evroot.adapters.static_gsplat_scene import StaticGsplatSceneAdapter
    ckpt = ROOT / cfg['reconstructions'].format(sequence=seq)
    traj = ROOT / 'data/processed/m3ed' / seq / 'trajectory'
    return StaticGsplatSceneAdapter.from_checkpoint(ckpt, traj, width=1280, height=720)


def stage_prepare(cfg, a):
    from evroot.io.m3ed import read_events
    from evroot.sim2real.depth import lidar_points_in_event_world, project_depth
    root = cfg['root']; (root / 'targets').mkdir(parents=True, exist_ok=True)
    segs, skipped = plan_segments(cfg)
    want_real = {'val', 'dev_test', 'test'} | ({'train'} if cfg.get('real_events_reference', True) else set())
    dev = torch.device('cuda')
    pts_cache = {}
    for split, rows in segs.items():
        for sg in shard(rows, a.shard_index, a.shard_count):
            f = root / 'targets' / f'{sg["name"]}.npz'
            if not f.is_file():
                seq = sg['sequence']
                if seq not in pts_cache:
                    pts = lidar_points_in_event_world(m3ed_pcd(seq), m3ed_raw_h5(seq), int(cfg.get('lidar_max_points', 30_000_000)),
                                                      cache=root / 'lidar' / f'{seq}.npy')
                    pts_cache = {seq: torch.from_numpy(pts).to(dev)}
                scene = native_scene(cfg, seq); depth = []
                for t in sg['times']:
                    _, _, cam, _ = scene.sample_with_tangent(float(t))
                    depth.append(project_depth(pts_cache[seq], cam.world_to_camera, cam.intrinsics, 1280, 720, cfg['roi'],
                                               far=float(cfg.get('max_depth_m', 80.0))).cpu().numpy())
                extra = {}
                if split in want_real:
                    m = _manifest(seq); o = m['origin_us']
                    ev = read_events(m3ed_raw_h5(seq), o + round((sg['start'] - 0.01) * 1e6), o + round(sg['end'] * 1e6),
                                     origin_us=o, roi=tuple(cfg['roi']))
                    extra = {f'real_{k}': getattr(ev, k).numpy() for k in ('x', 'y', 't', 'p')}
                tmp = f.with_suffix('.tmp.npz')
                np.savez_compressed(tmp, depth=np.stack(depth).astype(np.float32), times=np.asarray(sg['times']), **extra)
                os.replace(tmp, f)
            with np.load(f) as z:
                d = z['depth']; sg['coverage'] = float((d > 0).mean())
            print(f'{split} {sg["name"]}: coverage {sg["coverage"]:.3f}', flush=True)
    if a.shard_count == 1 or a.shard_index == 0:
        write_json(root / 'plan.json', dict(config=cfg['_path'], roi=cfg['roi'], plan=segs, skipped=skipped,
                                            note='dev_test segments were inspected during development; test never was'))
        print({k: len(v) for k, v in segs.items()}, 'skipped', len(skipped))


# --------------------------------------------------------------- generate ----
def sim_signature(cfg):
    keys = ('method_config', 'contrast', 'phase_seed', 'dense_fps', 'native_fps', 'roi', 'segment_s', 'reconstructions')
    spec = {k: cfg.get(k) for k in keys} | dict(radiometry=os.environ.get('EVENTGS_RADIOMETRY', 'none'))
    return signature(spec, [ROOT / cfg['method_config']])


def stage_generate(cfg, a):
    from evroot.evaluation.provenance import configure_renderer
    from evroot.evaluation.time_grid import regular_time_grid
    from evroot.evaluation.dense_frame_oracle import events_from_log_sequence
    from evroot.renderer.scene_tangent_session import SceneTangentRenderSession
    from evroot.sensor.initial_phase import phase_reference
    from evroot.sensor import radiometry
    from experiments.scripts.evaluation_core import _run_event_time
    from experiments.scripts.compare_real_simulators import render_logs, native, voltmeter
    git = require_clean(a.allow_dirty)
    root = cfg['root']; P = plan(cfg)['plan']
    method = yaml.safe_load((ROOT / cfg['method_config']).read_text()); configure_renderer(method)
    eps = float(method['event_camera']['luminance_epsilon']); C = float(cfg['contrast']); roi = tuple(cfg['roi'])
    sims = generated_simulators(cfg) if a.simulators == ['all'] else a.simulators
    sig = sim_signature(cfg)
    segs = shard(P['train'] + P['val'], a.shard_index, a.shard_count)
    for sg in segs:
        cell = root / 'events' / sg['name']
        try:
            lock = CellLock(cell); lock.__enter__()
        except BlockingIOError as e:
            print('[locked]', e, flush=True); continue
        try:
            cell.mkdir(parents=True, exist_ok=True)
            meta_p = cell / 'meta.json'
            meta = json.loads(meta_p.read_text()) if meta_p.is_file() else dict(signature=sig, git=git)
            if meta.get('signature') != sig:
                raise SystemExit(f'{cell}: events were generated with a different simulator configuration; use a new root')
            todo = [s for s in sims if not (cell / f'{fname(s)}.npz').is_file()]
            if not todo:
                continue
            scene = native_scene(cfg, sg['sequence'])
            warm = sg['start'] - 0.01; end = sg['end']
            scene = scene.crop_camera(*roi).with_swept_support(warm, end)
            def save(name, ev):
                arr = {k: (getattr(ev, k).numpy() if hasattr(getattr(ev, k), 'numpy') else np.asarray(getattr(ev, k))) for k in 'xytp'}
                tmp = cell / f'{fname(name)}.tmp.npz'; np.savez_compressed(tmp, **arr); os.replace(tmp, cell / f'{fname(name)}.npz')
            if 'street_event_gs' in todo or ('budget_ffe' not in meta and any('@budget' in s for s in todo)):
                ev, wall, diag = _run_event_time(scene, warm, end, method['event_time'], 'analytic_fused_cuda', .1, eps, C, C,
                                                 phase_seed=int(cfg.get('phase_seed', 0)), phase_origin=roi[:2], phase_policy='directional')
                ffe = float(getattr(diag, 'billed_total_query_ffe', getattr(diag, 'endpoint_query_ffe', 0.0)))
                save('street_event_gs', ev); meta.update(budget_ffe=ffe, direct_wall_s=wall, direct_events=int(len(ev.t)))
                print(f'{sg["name"]} street_event_gs: {len(ev.t)} events, {wall:.1f}s, ffe {ffe:.0f}', flush=True)
                todo = [s for s in todo if s != 'street_event_gs']
            if todo:
                startup = SceneTangentRenderSession(scene, backend='analytic_fused_cuda', near_plane=.1, luminance_epsilon=eps,
                                                    tile_size=int(method['event_time']['tile_size']), time_range=(warm, end))(warm)
                reference = phase_reference(startup.log_luminance, C, C, seed=int(cfg.get('phase_seed', 0)), origin=roi[:2],
                                            direction=startup.dlog_luminance_dt).cpu()
                residual = (startup.log_luminance.cpu().double() - reference).numpy()
                rates = dict(dense=float(cfg.get('dense_fps', 4000)), native=float(cfg.get('native_fps', 25)))
                if 'budget_ffe' in meta: rates['budget'] = max(2., meta['budget_ffe']) / (end - warm)
                for tag in PROTOCOLS:
                    want = [s for s in todo if (s.split('@')[1] if '@' in s else 'dense') == tag and s.split('@')[0] in BASELINES]
                    if tag == 'dense' and 'dvs_voltmeter' in todo: want.append('dvs_voltmeter')
                    if not want: continue
                    times = regular_time_grid(warm, end, 1 / rates[tag])
                    if len(times) < 2: times = np.asarray([warm, end])
                    logs = render_logs(scene, times, eps)
                    for s in want:
                        base = s.split('@')[0]
                        if s == 'dvs_voltmeter':
                            ev = voltmeter(cell, logs, times, eps)
                        elif base == 'rgb_float':
                            ev = events_from_log_sequence(logs, times, contrast_positive=C, contrast_negative=C,
                                                          initial_reference=logs[0].double() - torch.from_numpy(residual))
                        else:
                            ev = native(base.split('_')[0], cell, tag, logs, times, residual, C, eps)
                        save(s, ev); print(f'{sg["name"]} {s}: {len(ev.t)} events ({len(times)} frames)', flush=True)
                    meta[f'frames_{tag}'] = int(len(times))
            meta['radiometry'] = radiometry.describe(); meta['contrast'] = C
            write_json(meta_p, meta)
        finally:
            lock.__exit__(None, None, None)


# ----------------------------------------------------------------- voxels ----
def _events_for(cfg, sg, sim):
    root = cfg['root']
    if sim == REAL_REF or sg['split'] in ('dev_test', 'test'):
        with np.load(root / 'targets' / f'{sg["name"]}.npz') as z:
            return {k: z[f'real_{k}'] for k in 'xytp'}
    src = 'street_event_gs' if sim in CONTROLS else sim
    f = root / 'events' / sg['name'] / f'{fname(src)}.npz'
    if not f.is_file(): raise FileNotFoundError(f)
    with np.load(f) as z: return {k: z[k] for k in 'xytp'}


def voxel_arrays(cfg, split, sim):
    """(voxels float16 [N,B,H,W], depth float32 [N,H,W]) for one split/simulator, cached on disk."""
    from evroot.sim2real.depth import build_samples
    root = cfg['root']; P = plan(cfg)['plan']
    key = 'real' if split in ('dev_test', 'test') else sim
    cache = root / 'voxels' / f'{fname(key)}_{split}.pt'
    if cache.is_file():
        d = torch.load(cache, weights_only=False); return d['voxels'], d['depth']
    V, D = [], []
    for sg in P[split]:
        ev = _events_for(cfg, sg, sim)
        with np.load(root / 'targets' / f'{sg["name"]}.npz') as z: depth, times = z['depth'], z['times']
        for smp in build_samples(ev, depth, times, window_s=float(cfg['window_s']), bins=int(cfg.get('bins', 5)), name=sg['name']):
            V.append(smp.voxel.half()); D.append(smp.depth)
    V = torch.stack(V); D = torch.stack(D)
    if sim == 'control_zero' and split in ('train', 'val'):
        V = torch.zeros_like(V)
    if sim == 'control_shuffled' and split in ('train', 'val'):
        g = torch.Generator().manual_seed(12345); H, W = V.shape[-2:]
        perm = torch.randperm(H * W, generator=g)
        V = V.flatten(2)[:, :, perm].view_as(V)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix('.tmp'); torch.save(dict(voxels=V, depth=D), tmp); os.replace(tmp, cache)
    return V, D


def stage_voxels(cfg, a):
    sims = simulators(cfg) if a.simulators == ['all'] else a.simulators
    for sim in shard(sims, a.shard_index, a.shard_count):
        for split in ('train', 'val'):
            V, _ = voxel_arrays(cfg, split, sim); print(sim, split, tuple(V.shape), flush=True)
    for split in ('dev_test', 'test'):
        V, _ = voxel_arrays(cfg, split, 'real'); print('real', split, tuple(V.shape), flush=True)


# ------------------------------------------------------------------ train ----
def _test_eval(cfg, net, dev):
    from evroot.sim2real.depth import evaluate_arrays
    out = {}
    for split in ('test', 'dev_test'):
        V, D = voxel_arrays(cfg, split, 'real')
        if len(V): out[split] = evaluate_arrays(net, V, D, dev)
    return out


def _tc(cfg, seed):
    from evroot.sim2real.depth import TrainConfig
    return TrainConfig(iterations=int(cfg.get('iterations', 2000)), batch=int(cfg.get('batch', 8)), lr=float(cfg.get('lr', 3e-4)),
                       width=int(cfg.get('width', 32)), seed=seed, val_every=int(cfg.get('val_every', 500)),
                       checkpoint_every=int(cfg.get('checkpoint_every', 500)))


def _data_digest(*tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(str(tuple(t.shape)).encode()); flat = t.flatten()
        h.update(flat[::max(1, flat.numel() // 2_000_000)].float().numpy().tobytes())  # strided, content-dependent
    return h.hexdigest()


def train_signature(cfg, sim, seed, arrays=None, code=None):
    tv, td, vv, vd = arrays if arrays is not None else (*voxel_arrays(cfg, 'train', sim), *voxel_arrays(cfg, 'val', sim))
    return signature(dict(sim=sim, seed=seed, train=vars(_tc(cfg, seed)), data=_data_digest(tv, td, vv, vd), config=cfg['_path']),
                     [Path(cfg['_path'])], code if code is not None else code_fingerprint())


def train_one(cfg, sim, seed, run_dir, git, dev):
    from evroot.sim2real.depth import train_depth_resumable, load_net
    tv, td = voxel_arrays(cfg, 'train', sim); vv, vd = voxel_arrays(cfg, 'val', sim)
    tc = _tc(cfg, seed)
    sig = train_signature(cfg, sim, seed, (tv, td, vv, vd))
    res_p = run_dir / 'result.json'
    if res_p.is_file():
        prior = json.loads(res_p.read_text())
        if prior['signature'] == sig: print(f'[skip] {run_dir.name}', flush=True); return prior
        raise SystemExit(f'{run_dir}: result with a different signature exists; use a new root')
    sig_p = run_dir / 'signature.txt'
    if sig_p.is_file() and sig_p.read_text().strip() != sig:
        raise SystemExit(f'{run_dir}: checkpoints belong to a different configuration; use a new root')
    run_dir.mkdir(parents=True, exist_ok=True); sig_p.write_text(sig)
    t0 = time.time()
    state = train_depth_resumable(tv, td, vv, vd, tc, dev, run_dir)
    best = load_net(run_dir / 'best.pt', tv.shape[1], tc.width, dev)
    last = load_net(run_dir / 'last.pt', tv.shape[1], tc.width, dev)
    res = dict(simulator=sim, seed=seed, signature=sig, git=git, train_samples=int(len(tv)), val_samples=int(len(vv)),
               best_val=state['best'], val_curve=state['val'], train_silog_last=float(np.mean(state['history'][-100:])),
               best=_test_eval(cfg, best, dev), last=_test_eval(cfg, last, dev), config=vars(tc), wall_s=time.time() - t0)
    write_json(res_p, res)
    m = res['best']['test']['absolute']
    print(f'[sim2real-depth] {sim} seed{seed}: TEST absrel={m["abs_rel"]:.4f} rmse_log={m["rmse_log"]:.4f} d1={m["d1"]:.4f} '
          f'(best val it {state["best"]["it"]})', flush=True)
    return res


def stage_train(cfg, a):
    git = require_clean(a.allow_dirty)
    dev = torch.device('cuda'); torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '2')))
    sims = simulators(cfg) if a.simulators == ['all'] else a.simulators
    jobs = shard([(s, k) for s in sims for k in a.seeds], a.shard_index, a.shard_count)
    if a.dry_run:
        print(jobs); return
    for sim, seed in jobs:
        run_dir = cfg['root'] / 'runs' / f'{fname(sim)}_seed{seed}'
        try:
            lock = CellLock(run_dir); lock.__enter__()
        except BlockingIOError as e:
            print('[locked]', e, flush=True); continue
        try:
            train_one(cfg, sim, seed, run_dir, git, dev)
        finally:
            lock.__exit__(None, None, None)


def stage_repro(cfg, a):
    """Same voxels, same seed, trained twice: checks the training pipeline itself."""
    from evroot.sim2real.depth import train_depth_resumable, load_net, evaluate_arrays
    git = require_clean(a.allow_dirty); dev = torch.device('cuda')
    sim = a.simulators[0] if a.simulators != ['all'] else 'street_event_gs'
    tv, td = voxel_arrays(cfg, 'train', sim); vv, vd = voxel_arrays(cfg, 'val', sim)
    tc = _tc(cfg, a.seeds[0]); tc.iterations = int(a.repro_iterations); tc.val_every = tc.checkpoint_every = tc.iterations
    out = {}; nets = []
    for rep in (0, 1):
        d = cfg['root'] / 'repro' / f'{fname(sim)}_seed{tc.seed}_rep{rep}'
        if d.exists():
            raise SystemExit(f'{d} exists; repro runs are never resumed (remove nothing: pick a new root or seed)')
        train_depth_resumable(tv, td, vv, vd, tc, dev, d)
        nets.append(load_net(d / 'last.pt', tv.shape[1], tc.width, dev))
        V, D = voxel_arrays(cfg, 'test', 'real'); out[f'rep{rep}'] = evaluate_arrays(nets[-1], V, D, dev)['absolute']
    wd = max(float((p0 - p1).abs().max()) for p0, p1 in zip(nets[0].parameters(), nets[1].parameters()))
    out.update(simulator=sim, seed=tc.seed, iterations=tc.iterations, max_weight_abs_diff=wd, git=git,
               metric_abs_diff={k: abs(out['rep0'][k] - out['rep1'][k]) for k in ('abs_rel', 'rmse_log', 'silog', 'd1')})
    write_json(cfg['root'] / 'repro' / f'{fname(sim)}_seed{tc.seed}.json', out); print(json.dumps(out, indent=1))


# ---------------------------------------------------------------- summary ----
def stage_summary(cfg, a):
    root = cfg['root']; rows = {}
    for f in sorted((root / 'runs').glob('*/result.json')):
        r = json.loads(f.read_text()); rows.setdefault(r['simulator'], []).append(r)
    expected = simulators(cfg); seeds = a.seeds
    keys = [('absolute', 'abs_rel'), ('absolute', 'rmse_log'), ('absolute', 'silog'), ('absolute', 'd1'),
            ('median_scaled', 'abs_rel'), ('median_scaled', 'd1')]
    text = [f'# Sim-to-real event depth ({cfg["_path"]})', '',
            'Primary: `test` (never inspected). `dev_test` was inspected during development (diagnostic only).',
            'Checkpoint = best simulated-validation SILog. Controls: control_zero (no events), control_shuffled (spatially permuted).',
            f'`{REAL_REF}` = trained on real penno/horse events (real-data reference, not an upper bound).', '']
    summary = {}
    for split in ('test', 'dev_test'):
        text += [f'## {split}', '', '| training events | seeds | ' + ' | '.join(f'{g[:3]}.{k}' for g, k in keys) + ' |',
                 '|' + '---|' * (2 + len(keys))]
        for sim in expected:
            rs = [r for r in rows.get(sim, []) if split in r['best']]
            if not rs:
                text.append(f'| {sim} | 0 | ' + ' | '.join('—' for _ in keys) + ' |'); continue
            vals = {f'{g}.{k}': [r['best'][split][g][k] for r in rs] for g, k in keys}
            summary[f'{split}/{sim}'] = dict(seeds=sorted(r['seed'] for r in rs), **{k: (float(np.mean(v)), float(np.std(v))) for k, v in vals.items()})
            text.append(f'| {sim} | {len(rs)} | ' + ' | '.join(f'{np.mean(v):.4f}±{np.std(v):.4f}' for v in vals.values()) + ' |')
        text.append('')
    missing = [(s, k) for s in expected for k in seeds if not any(r['seed'] == k for r in rows.get(s, []))]
    formal = all(r['git'].get('formal', False) for rs in rows.values() for r in rs)
    text += [f'Missing runs: {len(missing)}; formal={formal}; state={"FINAL" if not missing and formal else "INCOMPLETE"}']
    for f in sorted((root / 'repro').glob('*.json')):
        r = json.loads(f.read_text()); text.append(f'Reproducibility {f.stem}: max |Δw| {r["max_weight_abs_diff"]:.3g}, |Δmetric| {r["metric_abs_diff"]}')
    (root / 'summary.md').write_text('\n'.join(text) + '\n'); write_json(root / 'summary.json', summary); print('\n'.join(text))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=('prepare', 'generate', 'voxels', 'train', 'repro', 'summary'))
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--simulators', nargs='+', default=['all'])
    ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--repro-iterations', type=int, default=1000)
    ap.add_argument('--shard-index', type=int, default=0)
    ap.add_argument('--shard-count', type=int, default=1)
    ap.add_argument('--allow-dirty', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(); cfg = load_cfg(a.config)
    dict(prepare=stage_prepare, generate=stage_generate, voxels=stage_voxels, train=stage_train, repro=stage_repro,
         summary=stage_summary)[a.stage](cfg, a)


if __name__ == '__main__':
    raise SystemExit(main())
