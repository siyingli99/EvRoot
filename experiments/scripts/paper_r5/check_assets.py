#!/usr/bin/env python3
"""Check that every asset the paper experiments read exists on this machine.

  python experiments/scripts/paper_r5/check_assets.py                 # all experiments
  python experiments/scripts/paper_r5/check_assets.py --only m3ed sim2real
Prints MISSING lines (with the experiment that needs them) and a transfer list
(--write-transfer-list FILE) relative to the repository root.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from experiments.scripts.paper_r5.common import m3ed_pcd, m3ed_raw_h5  # noqa: E402


def need(items, exp, path, kind='file'):
    items.append((exp, Path(path), kind))


def collect(only):
    items = []
    syn = yaml.safe_load((ROOT / 'experiments/configs/paper_r5/synthetic.yaml').read_text())
    if 'synthetic' in only or 'long' in only:
        need(items, 'synthetic', ROOT / 'experiments/configs/benchmark_manifest.yaml')
        scenes = set()
        for e in ('main', 'frontier', 'ablation'):
            scenes |= {str(s).zfill(3) for s in syn[e]['scenes']}
        for s in sorted(scenes):
            need(items, 'synthetic', ROOT / f'data/checkpoints/pandaset/{s}/model.pth')
            need(items, 'synthetic', ROOT / f'data/checkpoints/pandaset/{s}/config.yaml')
            need(items, 'synthetic', ROOT / f'data/trajectories/pandaset/{s}', 'dir')
        need(items, 'synthetic', ROOT / 'third_party/envs/esim/bin/python')
        need(items, 'synthetic', ROOT / 'third_party/v2e/v2ecore', 'dir')
    if 'long' in only:
        ex = yaml.safe_load((ROOT / 'experiments/configs/paper_r5/experiments_r5.yaml').read_text())
        for s in ex['scale']['nuscenes_scenes']:
            need(items, 'long', ROOT / f'data/checkpoints/nuscenes/{str(s).zfill(3)}/model.pth')
            need(items, 'long', ROOT / f'data/trajectories/nuscenes/{str(s).zfill(3)}', 'dir')
    if 'm3ed' in only:
        m = yaml.safe_load((ROOT / 'experiments/configs/paper_r5/m3ed.yaml').read_text())
        for s in m['sequences']:
            need(items, 'm3ed', m3ed_raw_h5(s))
            need(items, 'm3ed', ROOT / f'data/processed/m3ed/{s}/manifest.json')
            need(items, 'm3ed', ROOT / f'data/processed/m3ed/{s}/trajectory', 'dir')
            need(items, 'm3ed', ROOT / f'data/reconstructions/m3ed/{s}/ckpts/ckpt_29999_rank0.pt')
        need(items, 'm3ed', ROOT / 'third_party/DVS-Voltmeter', 'dir')
        need(items, 'm3ed', ROOT / 'third_party/envs/esim/bin/python')
    if 'sim2real' in only:
        c = yaml.safe_load((ROOT / 'experiments/configs/paper_r5/sim2real_depth.yaml').read_text())
        for s in c['train_sequences'] + c['test_sequences']:
            need(items, 'sim2real', m3ed_raw_h5(s)); need(items, 'sim2real', m3ed_pcd(s))
            need(items, 'sim2real', ROOT / f'data/processed/m3ed/{s}/manifest.json')
            need(items, 'sim2real', ROOT / f'data/processed/m3ed/{s}/trajectory', 'dir')
            need(items, 'sim2real', ROOT / c['reconstructions'].format(sequence=s))
        need(items, 'sim2real', ROOT / 'third_party/DVS-Voltmeter', 'dir')
    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--only', nargs='+', default=['synthetic', 'long', 'm3ed', 'sim2real'])
    ap.add_argument('--write-transfer-list', type=Path)
    a = ap.parse_args()
    items = collect(set(a.only)); missing = []
    for exp, p, kind in items:
        ok = p.is_dir() if kind == 'dir' else p.is_file()
        if not ok:
            missing.append((exp, p)); print(f'MISSING [{exp}] {p}')
    try:
        import torch  # noqa: F401  (loads libc10 for the extension)
        from evroot.renderer.cuda_tangent_rasterizer import _try_load_cuda_ext
        assert _try_load_cuda_ext() is not None
        print('CUDA extension: importable')
    except Exception as e:  # noqa: BLE001
        print(f'MISSING [all] CUDA extension not importable ({e!r}); run scripts/setup_env.sh')
        missing.append(('all', 'eventgs_cuda_tangent'))
    if a.write_transfer_list:
        rel = []
        for exp, p, kind in items:
            try: rel.append(str(p.resolve().relative_to(ROOT.resolve())) + ('/' if kind == 'dir' else ''))
            except ValueError: rel.append(str(p))
        a.write_transfer_list.write_text('\n'.join(sorted(set(rel))) + '\n')
    print(f'{len(items)} assets checked, {len(missing)} missing')
    return 1 if missing else 0


if __name__ == '__main__':
    raise SystemExit(main())
