#!/usr/bin/env python3
"""Run the TIDES generator on a EvRoot scene recipe (shared renderer).

  python tides_run.py --repo /path/to/EvRoot --recipe recipe.json --out OUTDIR
recipe.json: {"scene": {...EvRoot scene recipe...}, "session": {...}, "start": s, "end": e,
              "tides": {TidesConfig fields}, "initial_reference": "path.npy" | null}
The renderer environment variables are inherited from the calling process.
Writes OUTDIR/events.npz (x, y, t, p) and OUTDIR/diag.json.
"""
import argparse, json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo', type=Path, required=True)
    ap.add_argument('--recipe', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(a.repo.resolve()))
    import os; os.chdir(a.repo)
    import numpy as np, torch
    from tides_sim import TidesConfig, simulate_tides
    from experiments.scripts.paper_r6.scenes import build_scene, make_session
    r = json.loads(a.recipe.read_text())
    torch.set_num_threads(2)
    t0 = time.perf_counter()
    scene = build_scene(r['scene'])
    session = make_session(scene, r['session'], r['start'], r['end'])
    session(r['start']); session.clear(keep_scene_buffers=True)      # warm kernels/projection outside the timed region
    if torch.cuda.is_available(): torch.cuda.synchronize()
    setup = time.perf_counter() - t0
    init = None
    if r.get('initial_reference'):
        init = torch.from_numpy(np.load(r['initial_reference']))
    cfg = TidesConfig(**r['tides'])
    x, y, t, p, diag = simulate_tides(session, start=r['start'], end=r['end'], cfg=cfg, initial_reference=init)
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out / 'events.npz', x=x.numpy(), y=y.numpy(), t=t.numpy(), p=p.numpy())
    diag.update(setup_wall_s=setup, implementation='TIDES re-implementation (tides_sim)', torch=torch.__version__)
    (a.out / 'diag.json').write_text(json.dumps(diag, indent=2, default=float))
    print(json.dumps({k: diag[k] for k in ('events', 'queries', 'total_Q', 'wall_seconds')}))


if __name__ == '__main__':
    main()
