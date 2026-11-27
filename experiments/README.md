# experiments/

Entry points and pre-registered configurations of the paper experiments. Run them through
`scripts/reproduce/*.sh` (see the main README); every entry point is also usable on its own
(`python <script> --help`).

| path | content |
|---|---|
| `configs/benchmark_manifest.yaml` | PandaSet scenes, selected actor and the 4 windows per scene (chosen from motion statistics only) |
| `configs/paper_r5/` | synthetic main comparison and ablation, long sequences, M3ED inputs, simulated events for the flow task |
| `configs/paper_r6/` | TIDES / v2e-HDR rows, frontier, full-resolution M3ED (window registry `m3ed_windows_r6.json`), optical flow |
| `configs/paper_r7/` | TIDES emission-gate variants, M3ED tolerance sweep and scene fidelity |
| `configs/smoke.yaml` | one-cell installation check (not a result) |
| `scripts/paper_r5/synthetic.py` | synthetic benchmark: `main`, `frontier`, `ablation`, `summary` |
| `scripts/paper_r5/m3ed.py`, `scripts/paper_r7/m3ed_r7.py` | M3ED: `trajectories`, `refine`, `select`, `compare`, `fidelity`, `summary` |
| `scripts/sim2real_depth.py`, `scripts/sim2real_flow.py` | sim-to-real inputs and the optical-flow task |
| `scripts/run_long_benchmark.py` | long sequences |
| `scripts/calibration/calibrate_tolerance.py` | tolerance calibration |
| `scripts/run_inference.py` | EvRoot on one scene (used by `scripts/quick_start.sh`) |
| `scripts/download_m3ed.py`, `scripts/prepare_m3ed*.py` | M3ED download and preprocessing |
| `baselines/tides/` | TIDES re-implementation |

Registered test windows and ±100 ms around them are never used for training, selection or calibration.
