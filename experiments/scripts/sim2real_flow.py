#!/usr/bin/env python3
"""Round-6 sim-to-real event OPTICAL FLOW on M3ED (train on simulated events, select on
simulated validation segments, test on REAL events).  Replaces the round-5 depth task,
which failed its own control (all-zero input beat every event stream).

Re-uses, read-only, the round-5 sim-to-real assets (``reuse_root``): segment plan, LiDAR
depth targets, real events and every round-5 simulator event stream.  The run refuses to
start unless every key that defines those assets is identical to ``reuse_config`` and
the plan re-derives exactly.  New event streams (v2e HDR, the 10x-camera-rate protocol,
Voltmeter at that rate, TIDES re-implementation) are written under ``root``.

Splits: train / val (simulated, penno + horse), dev_test (real Rittenhouse segments that
were inspected during development; diagnostic + protocol gate only), test (real, never
inspected; primary).

Stages:
  check     spec equality with reuse_config and plan re-derivation (also run by every stage)
  flowgt    static-world flow targets from the round-5 LiDAR depth and GT poses
  generate  missing simulator event streams for train+val segments (one writer per segment)
  voxels    cache voxels/flow per (simulator, split)
  gate      PRE-REGISTERED protocol gate: real_events_reference and control_zero, seed 0;
            passes iff dev_test EPE(real_events_reference) <= gate.ratio * EPE(control_zero).
            If it fails, no simulator is trained and the task is reported as not informative.
  train     one network per (simulator, seed); refuses to run before a passed gate
  repro     same voxels/seed trained twice (pipeline determinism)
  summary   test (primary) and dev_test tables, gate result, controls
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

from experiments.scripts.paper_r5.common import CellLock, code_fingerprint, require_clean, shard, signature, write_json  # noqa: E402

CONTROLS = ('control_zero', 'control_shuffled')
REAL_REF = 'real_events_reference'
# keys that define the re-used round-5 assets: must be identical to reuse_config
SPEC_KEYS = ('reconstructions', 'method_config', 'train_sequences', 'test_sequences', 'roi', 'window_s', 'contrast',
             'phase_seed', 'dense_fps', 'native_fps', 'exclusion_s', 'lidar_max_points', 'max_depth_m', 'segment_s',
             'dev_test_fractions', 'train_fractions', 'val_fractions', 'test_fractions')


def load_cfg(path):
    cfg = yaml.safe_load(Path(path).read_text())
    base = yaml.safe_load((ROOT / cfg['reuse_config']).read_text())
    for k in SPEC_KEYS:
        if k in cfg and cfg[k] != base.get(k):
            raise SystemExit(f'{path}: {k} differs from {cfg["reuse_config"]}; the round-5 assets cannot be re-used')
        cfg[k] = base.get(k)
    cfg['_path'] = str(path)
    cfg['root'] = ROOT / cfg['root']; cfg['reuse_root'] = ROOT / cfg['reuse_root']
    return cfg


def fname(sim):
    return sim.replace('@', '_')


def protocol_rates(cfg, budget_ffe, duration):
    r = dict(dense=float(cfg['dense_fps']), native=float(cfg['native_fps']), tides10x=10.0 * float(cfg['native_fps']))
    if budget_ffe is not None:
        r['budget'] = max(2., budget_ffe) / duration
    return r


def simulators(cfg, with_controls=True):
    sims = ['street_event_gs']
    for p in cfg['protocols']:
        for b in cfg['baselines']:
            sims.append(b if p == 'dense' else f'{b}@{p}')
    for p in cfg.get('voltmeter_protocols', []):
        sims.append('dvs_voltmeter' if p == 'dense' else f'dvs_voltmeter@{p}')
    sims += list(cfg.get('tides_variants', []))
    if with_controls:
        sims += list(CONTROLS)
        if cfg.get('real_events_reference', True):
            sims.append(REAL_REF)
    return sims


def _manifest(seq):
    return json.loads((ROOT / 'data/processed/m3ed' / seq / 'manifest.json').read_text())


def plan(cfg):
    """Round-5 plan, verified against a re-derivation from the (identical) spec."""
    if os.environ.get('EVENTGS_M3ED_WINDOW_REGISTRY'):
        raise SystemExit('unset EVENTGS_M3ED_WINDOW_REGISTRY: the round-5 plan used the processed manifests')
    from experiments.scripts.sim2real_depth import plan_segments
    P = json.loads((cfg['reuse_root'] / 'plan.json').read_text())
    derived, _ = plan_segments(cfg)
    for split, rows in derived.items():
        a = [(r['name'], round(r['start'], 9), round(r['end'], 9)) for r in rows]
        b = [(r['name'], round(r['start'], 9), round(r['end'], 9)) for r in P['plan'][split]]
        if a != b:
            raise SystemExit(f'plan mismatch for {split}: the round-5 assets do not correspond to this spec')
    if list(P['roi']) != list(cfg['roi']):
        raise SystemExit('ROI mismatch with round-5 plan')
    return P['plan']


def stage_check(cfg, a):
    P = plan(cfg)
    miss = [sg['name'] for rows in P.values() for sg in rows if not (cfg['reuse_root'] / 'targets' / f'{sg["name"]}.npz').is_file()]
    print({k: len(v) for k, v in P.items()}, 'missing targets:', len(miss))
    if miss: raise SystemExit(f'missing round-5 targets: {miss[:5]}')
    have = {}
    for sim in simulators(cfg, with_controls=False):
        n = sum(1 for sg in P['train'] + P['val'] if _event_file(cfg, sg, sim) is not None)
        have[sim] = n
    print('event streams available (train+val segments of', len(P['train'] + P['val']), '):', json.dumps(have, indent=1))


# ---------------------------------------------------------------- flow GT ----
def stage_flowgt(cfg, a):
    from experiments.scripts.sim2real_depth import native_scene
    from evroot.sim2real.flow import flow_from_depth
    P = plan(cfg); out = cfg['root'] / 'flow_targets'; out.mkdir(parents=True, exist_ok=True)
    rows = [sg for split in ('train', 'val', 'dev_test', 'test') for sg in P[split]]
    scenes = {}
    for sg in shard(rows, a.shard_index, a.shard_count):
        f = out / f'{sg["name"]}.npz'
        if f.is_file():
            continue
        seq = sg['sequence']
        if seq not in scenes:
            scenes = {seq: native_scene(cfg, seq)}
        with np.load(cfg['reuse_root'] / 'targets' / f'{sg["name"]}.npz') as z:
            depth, times = z['depth'], z['times']
        cams = [scenes[seq].sample_with_tangent(float(t))[2] for t in times]
        F, M = [], []
        for k in range(1, len(times)):
            fl, va = flow_from_depth(torch.from_numpy(depth[k - 1]), cams[k - 1].world_to_camera, cams[k].world_to_camera,
                                     cams[k].intrinsics, cfg['roi'])
            F.append(fl.numpy().astype(np.float16)); M.append(va.numpy())
        tmp = f.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, flow=np.stack(F), valid=np.stack(M), times=np.asarray(times[1:]), prev_times=np.asarray(times[:-1]))
        os.replace(tmp, f)
        mag = np.linalg.norm(np.stack(F).astype(np.float32), axis=1)[np.stack(M)]
        print(f'{sg["split"]} {sg["name"]}: valid {np.stack(M).mean():.3f}, |flow| mean {mag.mean():.2f} px p95 {np.percentile(mag, 95):.2f}', flush=True)


# --------------------------------------------------------------- generate ----
def _event_file(cfg, sg, sim):
    for base in (cfg['root'], cfg['reuse_root']):
        f = base / 'events' / sg['name'] / f'{fname(sim)}.npz'
        if f.is_file():
            return f
    return None


def sim_signature(cfg):
    keys = ('method_config', 'contrast', 'phase_seed', 'dense_fps', 'native_fps', 'roi', 'segment_s', 'reconstructions')
    spec = {k: cfg.get(k) for k in keys} | dict(radiometry=os.environ.get('EVENTGS_RADIOMETRY', 'none'), tides=cfg.get('tides_variants'))
    files = [ROOT / cfg['method_config']]
    if cfg.get('tides_variants'):
        from experiments.scripts.paper_r6.tides_bridge import tides_settings
        troot, _, _ = tides_settings(); files += sorted(troot.glob('tides_sim/*.py')) + [troot / 'tides_run.py', ROOT / 'experiments/configs/paper_r6/tides.yaml']
    return signature(spec, files)


def stage_generate(cfg, a):
    from evroot.evaluation.provenance import configure_renderer
    from evroot.evaluation.time_grid import regular_time_grid
    from evroot.evaluation.dense_frame_oracle import events_from_log_sequence
    from evroot.renderer.scene_tangent_session import SceneTangentRenderSession
    from evroot.sensor.initial_phase import phase_reference
    from evroot.sensor import radiometry
    from experiments.scripts.evaluation_core import _run_event_time
    from experiments.scripts.compare_real_simulators import render_logs, native, voltmeter
    from experiments.scripts.sim2real_depth import native_scene
    git = require_clean(a.allow_dirty)
    P = plan(cfg)
    method = yaml.safe_load((ROOT / cfg['method_config']).read_text()); configure_renderer(method)
    eps = float(method['event_camera']['luminance_epsilon']); C = float(cfg['contrast']); roi = tuple(cfg['roi'])
    sims = simulators(cfg, with_controls=False) if a.simulators == ['all'] else a.simulators
    sig = sim_signature(cfg)
    for sg in shard(P['train'] + P['val'], a.shard_index, a.shard_count):
        todo = [s for s in sims if _event_file(cfg, sg, s) is None]
        if not todo:
            continue
        cell = cfg['root'] / 'events' / sg['name']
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
            r5meta_p = cfg['reuse_root'] / 'events' / sg['name'] / 'meta.json'
            r5meta = json.loads(r5meta_p.read_text()) if r5meta_p.is_file() else {}
            budget_ffe = meta.get('budget_ffe', r5meta.get('budget_ffe'))
            scene = native_scene(cfg, sg['sequence'])
            warm = sg['start'] - 0.01; end = sg['end']
            scene = scene.crop_camera(*roi).with_swept_support(warm, end)

            def save(name, ev):
                arr = {k: (getattr(ev, k).numpy() if hasattr(getattr(ev, k), 'numpy') else np.asarray(getattr(ev, k))) for k in 'xytp'}
                tmp = cell / f'{fname(name)}.tmp.npz'; np.savez_compressed(tmp, **arr); os.replace(tmp, cell / f'{fname(name)}.npz')
            if 'street_event_gs' in todo or (budget_ffe is None and any('@budget' in s for s in todo)):
                ev, wall, diag = _run_event_time(scene, warm, end, method['event_time'], 'analytic_fused_cuda', .1, eps, C, C,
                                                 phase_seed=int(cfg['phase_seed']), phase_origin=roi[:2], phase_policy='directional')
                budget_ffe = float(getattr(diag, 'billed_total_query_ffe', getattr(diag, 'endpoint_query_ffe', 0.0)))
                meta.update(budget_ffe=budget_ffe)
                if 'street_event_gs' in todo:
                    save('street_event_gs', ev); todo.remove('street_event_gs')
            meta['reused_from'] = str(r5meta_p.parent) if r5meta else None
            if todo:
                startup = SceneTangentRenderSession(scene, backend='analytic_fused_cuda', near_plane=.1, luminance_epsilon=eps,
                                                    tile_size=int(method['event_time']['tile_size']), time_range=(warm, end))(warm)
                reference = phase_reference(startup.log_luminance, C, C, seed=int(cfg['phase_seed']), origin=roi[:2],
                                            direction=startup.dlog_luminance_dt).cpu()
                residual = (startup.log_luminance.cpu().double() - reference).numpy()
                del startup
                rates = protocol_rates(cfg, budget_ffe, end - warm)
                for tag in cfg['protocols']:
                    want = [s for s in todo if (s.split('@')[1] if '@' in s else 'dense') == tag
                            and (s.split('@')[0] in cfg['baselines'] or s.split('@')[0] == 'dvs_voltmeter')]
                    if not want: continue
                    times = regular_time_grid(warm, end, 1 / rates[tag])
                    if len(times) < 2: times = np.asarray([warm, end])
                    logs = render_logs(scene, times, eps)
                    for s in want:
                        base = s.split('@')[0]
                        if base == 'dvs_voltmeter':
                            vcell = cell / f'voltmeter_{tag}'; vcell.mkdir(exist_ok=True)
                            ev = voltmeter(vcell, logs, times, eps)
                        elif base == 'rgb_float':
                            ev = events_from_log_sequence(logs, times, contrast_positive=C, contrast_negative=C,
                                                          initial_reference=logs[0].double() - torch.from_numpy(residual))
                        elif base == 'v2ehdr_float':
                            ev = native('v2e', cell, tag, logs, times, residual, C, eps, hdr=True)
                        else:
                            ev = native(base.split('_')[0], cell, tag, logs, times, residual, C, eps)
                        save(s, ev); print(f'{sg["name"]} {s}: {len(ev.t)} events ({len(times)} frames)', flush=True)
                    meta[f'frames_{tag}'] = int(len(times))
                    (cell / f'input_{tag}.npz').unlink(missing_ok=True)      # large intermediate written by native()
                    del logs; torch.cuda.empty_cache()
                tv = [s for s in todo if s in cfg.get('tides_variants', [])]
                if tv:
                    from experiments.scripts.paper_r6.tides_bridge import run_tides
                    ck = ROOT / cfg['reconstructions'].format(sequence=sg['sequence'])
                    recipe = dict(kind='m3ed_base', checkpoint=str(ck), trajectory=str(ROOT / 'data/processed/m3ed' / sg['sequence'] / 'trajectory'),
                                  roi=list(roi), warm=warm, end=end)
                    sess = dict(near_plane=.1, luminance_epsilon=eps, tile_size=int(method['event_time']['tile_size']))
                    for v in tv:
                        evd, td = run_tides(v, recipe, sess, warm, end, C, C, cell / 'tides', initial_reference=reference.numpy())
                        tmp = cell / f'{v}.tmp.npz'; np.savez_compressed(tmp, **evd); os.replace(tmp, cell / f'{v}.npz')
                        meta[f'tides_{v}'] = {k: td.get(k) for k in ('events', 'queries', 'total_Q', 'wall_seconds')}
                        print(f'{sg["name"]} {v}: {len(evd["t"])} events, Q {td.get("total_Q")}', flush=True)
            meta['radiometry'] = radiometry.describe(); meta['contrast'] = C
            write_json(meta_p, meta)
        finally:
            lock.__exit__(None, None, None)


# ----------------------------------------------------------------- voxels ----
def _events_for(cfg, sg, sim):
    if sim == REAL_REF or sg['split'] in ('dev_test', 'test'):
        with np.load(cfg['reuse_root'] / 'targets' / f'{sg["name"]}.npz') as z:
            return {k: z[f'real_{k}'] for k in 'xytp'}
    src = 'street_event_gs' if sim in CONTROLS else sim
    f = _event_file(cfg, sg, src)
    if f is None: raise FileNotFoundError(f'{sg["name"]}/{src}: run the generate stage')
    with np.load(f) as z: return {k: z[k] for k in 'xytp'}


def flow_arrays(cfg, split, sim):
    """(voxels f16 [N,B,H,W], flow f16 [N,2,H,W], valid bool [N,H,W]) cached on disk."""
    from evroot.sim2real.flow import voxel_grid
    P = plan(cfg); key = 'real' if split in ('dev_test', 'test') else sim
    cache = cfg['root'] / 'voxels' / f'{fname(key)}_{split}.pt'
    if cache.is_file():
        d = torch.load(cache, weights_only=False); return d['voxels'], d['flow'], d['valid']
    V, F, M = [], [], []
    B = int(cfg['bins']); W = float(cfg['window_s'])
    for sg in P[split]:
        ev = _events_for(cfg, sg, sim); o = np.argsort(ev['t'], kind='stable')
        x, y, t, p = (np.asarray(ev[k])[o] for k in 'xytp')
        with np.load(cfg['root'] / 'flow_targets' / f'{sg["name"]}.npz') as z:
            fl, va, times = z['flow'], z['valid'], z['times']
        H, Wd = va.shape[1:]
        for k, tk in enumerate(times):
            V.append(voxel_grid(x, y, t, p, float(tk) - W, float(tk), B, H, Wd).half())
            F.append(torch.from_numpy(fl[k])); M.append(torch.from_numpy(va[k]))
    V = torch.stack(V); F = torch.stack(F); M = torch.stack(M)
    if sim == 'control_zero' and split in ('train', 'val'):
        V = torch.zeros_like(V)
    if sim == 'control_shuffled' and split in ('train', 'val'):
        g = torch.Generator().manual_seed(12345); H, Wd = V.shape[-2:]
        perm = torch.randperm(H * Wd, generator=g); V = V.flatten(2)[:, :, perm].view_as(V)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix('.tmp'); torch.save(dict(voxels=V, flow=F, valid=M), tmp); os.replace(tmp, cache)
    return V, F, M


def stage_voxels(cfg, a):
    sims = simulators(cfg) if a.simulators == ['all'] else a.simulators
    for sim in shard(sims, a.shard_index, a.shard_count):
        for split in ('train', 'val'):
            V, _, _ = flow_arrays(cfg, split, sim); print(sim, split, tuple(V.shape), flush=True)
    for split in ('dev_test', 'test'):
        V, _, _ = flow_arrays(cfg, split, 'real'); print('real', split, tuple(V.shape), flush=True)


# ------------------------------------------------------------------ train ----
def _tc(cfg, seed):
    from evroot.sim2real.flow import FlowTrainConfig
    return FlowTrainConfig(iterations=int(cfg['iterations']), batch=int(cfg['batch']), lr=float(cfg['lr']), width=int(cfg['width']),
                           seed=seed, val_every=int(cfg['val_every']), checkpoint_every=int(cfg['checkpoint_every']))


def _digest(*tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(str(tuple(t.shape)).encode()); flat = t.flatten()
        h.update(flat[::max(1, flat.numel() // 2_000_000)].float().numpy().tobytes())
    return h.hexdigest()


def _test_eval(cfg, net, dev):
    from evroot.sim2real.flow import evaluate_flow
    return {split: evaluate_flow(net, *flow_arrays(cfg, split, 'real'), dev) for split in ('test', 'dev_test')}


def train_one(cfg, sim, seed, run_dir, git, dev):
    from evroot.sim2real.flow import train_flow_resumable, load_flow_net
    tv, tf, tm = flow_arrays(cfg, 'train', sim); vv, vf, vm = flow_arrays(cfg, 'val', sim)
    tc = _tc(cfg, seed)
    sig = signature(dict(sim=sim, seed=seed, train=vars(tc), data=_digest(tv, tf, tm, vv, vf, vm), config=cfg['_path'], bins=cfg['bins']),
                    [Path(cfg['_path'])], code_fingerprint())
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
    state = train_flow_resumable(tv, tf, tm, vv, vf, vm, tc, dev, run_dir)
    best = load_flow_net(run_dir / 'best.pt', tv.shape[1], tc.width, dev)
    last = load_flow_net(run_dir / 'last.pt', tv.shape[1], tc.width, dev)
    res = dict(simulator=sim, seed=seed, signature=sig, git=git, train_samples=int(len(tv)), val_samples=int(len(vv)),
               best_val=state['best'], val_curve=state['val'], train_epe_last=float(np.mean(state['history'][-100:])),
               best=_test_eval(cfg, best, dev), last=_test_eval(cfg, last, dev), config=vars(tc), wall_s=time.time() - t0)
    write_json(res_p, res)
    m = res['best']['test']['pooled']
    print(f'[sim2real-flow] {sim} seed{seed}: TEST epe={m["epe"]:.3f} >3px={m["px3"]:.4f} outlier={m["outlier"]:.4f} '
          f'(|gt| {m["gt_mag"]:.2f}; best val it {state["best"]["it"]})', flush=True)
    return res


def _run_jobs(cfg, a, jobs):
    git = require_clean(a.allow_dirty)
    dev = torch.device('cuda'); torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '2')))
    out = {}
    for sim, seed in jobs:
        run_dir = cfg['root'] / 'runs' / f'{fname(sim)}_seed{seed}'
        try:
            lock = CellLock(run_dir); lock.__enter__()
        except BlockingIOError as e:
            print('[locked]', e, flush=True); continue
        try:
            out[sim, seed] = train_one(cfg, sim, seed, run_dir, git, dev)
        finally:
            lock.__exit__(None, None, None)
    return out


def gate_result(cfg):
    g = cfg['gate']; rs = {}
    for sim in (REAL_REF, 'control_zero'):
        f = cfg['root'] / 'runs' / f'{sim}_seed{int(g["seed"])}' / 'result.json'
        if not f.is_file(): return None
        rs[sim] = json.loads(f.read_text())['best'][g['split']]['pooled'][g['metric']]
    ok = rs[REAL_REF] <= float(g['ratio']) * rs['control_zero']
    return dict(passed=bool(ok), split=g['split'], metric=g['metric'], ratio=float(g['ratio']), seed=int(g['seed']),
                real_events_reference=rs[REAL_REF], control_zero=rs['control_zero'], achieved_ratio=rs[REAL_REF] / rs['control_zero'])


def stage_gate(cfg, a):
    g = cfg['gate']
    _run_jobs(cfg, a, [(REAL_REF, int(g['seed'])), ('control_zero', int(g['seed']))])
    r = gate_result(cfg)
    write_json(cfg['root'] / 'gate.json', r); print(json.dumps(r, indent=1))
    if not r['passed']:
        print('GATE FAILED: real events do not beat the no-event control on dev_test; simulators are NOT trained '
              '(report the task as not informative).', flush=True)
        return 3
    return 0


def stage_train(cfg, a):
    r = gate_result(cfg)
    if r is None or not r['passed']:
        raise SystemExit(f'protocol gate not passed ({r}); run the gate stage first')
    sims = simulators(cfg) if a.simulators == ['all'] else a.simulators
    jobs = shard([(s, k) for s in sims for k in a.seeds], a.shard_index, a.shard_count)
    if a.dry_run:
        print(jobs); return 0
    _run_jobs(cfg, a, jobs)
    return 0


def stage_repro(cfg, a):
    from evroot.sim2real.flow import train_flow_resumable, load_flow_net, evaluate_flow
    git = require_clean(a.allow_dirty); dev = torch.device('cuda')
    sim = a.simulators[0] if a.simulators != ['all'] else 'street_event_gs'
    tv, tf, tm = flow_arrays(cfg, 'train', sim); vv, vf, vm = flow_arrays(cfg, 'val', sim)
    tc = _tc(cfg, a.seeds[0]); tc.iterations = int(a.repro_iterations); tc.val_every = tc.checkpoint_every = tc.iterations
    out = {}; nets = []
    for rep in (0, 1):
        d = cfg['root'] / 'repro' / f'{fname(sim)}_seed{tc.seed}_rep{rep}'
        if d.exists():
            raise SystemExit(f'{d} exists; repro runs are never resumed (pick a new root or seed)')
        train_flow_resumable(tv, tf, tm, vv, vf, vm, tc, dev, d)
        nets.append(load_flow_net(d / 'last.pt', tv.shape[1], tc.width, dev))
        out[f'rep{rep}'] = evaluate_flow(nets[-1], *flow_arrays(cfg, 'test', 'real'), dev)['pooled']
    wd = max(float((p0 - p1).abs().max()) for p0, p1 in zip(nets[0].parameters(), nets[1].parameters()))
    out.update(simulator=sim, seed=tc.seed, iterations=tc.iterations, max_weight_abs_diff=wd, git=git,
               metric_abs_diff={k: abs(out['rep0'][k] - out['rep1'][k]) for k in ('epe', 'px3', 'outlier')})
    write_json(cfg['root'] / 'repro' / f'{fname(sim)}_seed{tc.seed}.json', out); print(json.dumps(out, indent=1))


def stage_summary(cfg, a):
    root = cfg['root']; rows = {}
    for f in sorted((root / 'runs').glob('*/result.json')):
        r = json.loads(f.read_text()); rows.setdefault(r['simulator'], []).append(r)
    gate = gate_result(cfg)
    expected = simulators(cfg); seeds = a.seeds
    keys = ('epe', 'px1', 'px3', 'outlier')
    text = [f'# Sim-to-real event optical flow ({cfg["_path"]})', '',
            'Primary: `test` (never inspected). `dev_test`: inspected during development (diagnostic, protocol gate).',
            'Checkpoint = best simulated-validation EPE. Controls: control_zero (no events), control_shuffled (spatially permuted).',
            f'`{REAL_REF}` = trained on real penno/horse events (real-data reference, not an upper bound).',
            f'Protocol gate (pre-registered): {json.dumps(gate)}', '']
    summary = dict(gate=gate)
    for split in ('test', 'dev_test'):
        text += [f'## {split}', '', '| training events | seeds | ' + ' | '.join(keys) + ' | |gt| |', '|' + '---|' * (3 + len(keys))]
        for sim in expected:
            rs = [r for r in rows.get(sim, []) if split in r['best']]
            if not rs:
                text.append(f'| {sim} | 0 | ' + ' | '.join('—' for _ in keys) + ' | — |'); continue
            vals = {k: [r['best'][split]['pooled'][k] for r in rs] for k in keys}
            summary[f'{split}/{sim}'] = dict(seeds=sorted(r['seed'] for r in rs), **{k: (float(np.mean(v)), float(np.std(v))) for k, v in vals.items()})
            text.append(f'| {sim} | {len(rs)} | ' + ' | '.join(f'{np.mean(v):.4f}±{np.std(v):.4f}' for v in vals.values())
                        + f' | {rs[0]["best"][split]["pooled"]["gt_mag"]:.2f} |')
        text.append('')
    missing = [(s, k) for s in expected for k in seeds if not any(r['seed'] == k for r in rows.get(s, []))]
    formal = all(r['git'].get('formal', False) for rs in rows.values() for r in rs)
    text += [f'Missing runs: {len(missing)}; formal={formal}; state={"FINAL" if not missing and formal else "INCOMPLETE"}']
    for f in sorted((root / 'repro').glob('*.json')):
        r = json.loads(f.read_text()); text.append(f'Reproducibility {f.stem}: max |Δw| {r["max_weight_abs_diff"]:.3g}, |Δmetric| {r["metric_abs_diff"]}')
    (root / 'summary.md').write_text('\n'.join(text) + '\n'); write_json(root / 'summary.json', summary); print('\n'.join(text))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=('check', 'flowgt', 'generate', 'voxels', 'gate', 'train', 'repro', 'summary'))
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--simulators', nargs='+', default=['all'])
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--repro-iterations', type=int, default=1000)
    ap.add_argument('--shard-index', type=int, default=0)
    ap.add_argument('--shard-count', type=int, default=1)
    ap.add_argument('--allow-dirty', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(); cfg = load_cfg(a.config)
    rc = dict(check=stage_check, flowgt=stage_flowgt, generate=stage_generate, voxels=stage_voxels, gate=stage_gate,
              train=stage_train, repro=stage_repro, summary=stage_summary)[a.stage](cfg, a)
    return int(rc or 0)


if __name__ == '__main__':
    raise SystemExit(main())
