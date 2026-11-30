<p align="center">
  <img src="assets/readme/evroot-logo.png" alt="EvRoot" width="101">
</p>

<p align="center">
  Siying Li, Yuhang Chen, An Xie, Yujia Zhao, Yuanbiao Cao, Ying Ni<sup>*</sup>, Jie Sun, Jian Sun, Haotian Shi<sup>*</sup><br>
  College of Transportation, Tongji University<br>
  <sup>*</sup> Corresponding authors
</p>

<p align="center">
  <img src="assets/readme/evroot-teaser.png" alt="EvRoot teaser showing simulated event streams in Gaussian driving scenes and comparisons with real recordings." width="900">
</p>

This is the official repository for [**Events as Roots: Error-Controlled Continuous-Time Event Simulation in Gaussian Driving Scenes**](https://arxiv.org/abs/2611.37103).

EvRoot simulates an event camera on a scene represented by 3D Gaussians. Each event is treated as a root
of the brightness-threshold equation L(t) − L_ref = ±C, and its time is solved directly under an explicit
time tolerance ε_t instead of being read off densely rendered frames.

- an **analytic tangent renderer** returns log brightness and its time derivative in one pass;
- an **embedded Hermite controller** refines a time interval only until a coarse and a refined interpolant
  agree on the number, polarity and timing of crossings within ε_t;
- **visibility-aware bracketing** places events correctly at occlusion boundaries;
- **sparse tile scheduling** renders only the 8×8 tiles that still need refinement.

On the synthetic driving benchmark, EvRoot reaches 99.88 % F1 at 5 µs, on par with 64 kHz frame-driven
simulation, with about 1/100 of the rendered image area and 5× less time.

## Contents

```
evroot/                 library: renderer (+ CUDA sources), event-time controller, sensor model, I/O, evaluation
configs/                simulator settings; configs/inference_r5.yaml holds the paper parameters
experiments/            experiment entry points, pre-registered configs and the TIDES re-implementation
scripts/                one script per task (setup, data, quick start, training, reproduction)
tools/                  event visualization, asset packaging
third_party/            vendored baselines: v2e and DVS-Voltmeter (MIT)
tests/                  unit tests
```

## 1. Installation

Linux with an NVIDIA GPU (driver for CUDA 12.8), conda, and the CUDA 12.8 toolkit for building the
extension. Tested on Ubuntu 22.04 (WSL2) with an RTX 5090.

```bash
git clone https://github.com/siyingli99/EvRoot.git && cd EvRoot
bash scripts/setup_env.sh          # conda env "evroot" + CUDA extension + self-check
```

`scripts/setup_env.sh` creates a conda environment with Python 3.10, installs `requirements.txt`
(PyTorch 2.7.0+cu128, gsplat 1.3.0, ...) and the package in editable mode, and builds the CUDA extension in
`evroot/renderer/cuda/`. It uses your own conda and pip channel settings. Use `EVROOT_ENV=<name>` for another environment name and `CUDA_HOME` if nvcc is
not in `/usr/local/cuda-12.8` or `/usr/local/cuda`. All other scripts activate the environment themselves.

The baselines (ESIM, TIDES) are only needed to reproduce the paper comparisons:

```bash
bash scripts/setup_baselines.sh    # official esim_torch (pinned commit) + our TIDES re-implementation
```

## 2. Data

```bash
bash scripts/download_assets.sh pandaset   # 8 PandaSet scenes (~4.1 GB): quick start, synthetic benchmark
bash scripts/download_assets.sh nuscenes   # 8 nuScenes scenes (~3.3 GB): long-sequence experiment
bash scripts/download_m3ed.sh              # M3ED (~125 GB) + preprocessing + scene reconstruction
```

The driving scenes are OmniRe reconstructions with their camera trajectories. M3ED is downloaded from the
official bucket (three sequences only, resumable) and reconstructed locally. See [`data/README.md`](data/README.md)
for the layout.

## 3. Quick start

```bash
bash scripts/quick_start.sh
```

This simulates 0.2 s of events at 346×260 on PandaSet scene 032 (ego motion and moving vehicles) and writes
`outputs/quick_start/032/events.h5` together with a count map and an event video. Other scenes, times or
resolutions:

```bash
SCENE=120 START=1.0 DURATION=0.5 WIDTH=640 HEIGHT=480 bash scripts/quick_start.sh
```

Events are stored as HDF5 (`events/x`, `events/y`, `events/t` in seconds, `events/p` ∈ {−1, +1}):

```python
from evroot.io.event_reader import read_events
events, attrs = read_events("outputs/quick_start/032/events.h5")
print(len(events.t), attrs["width"], attrs["height"])
```

The simulator settings are in `configs/inference_r5.yaml`: base interval Δ = 8 ms, time tolerance
ε_t = 4 µs (`event_time.time_error_tolerance`), safety factor s = 2, visibility bracket b = 2 µs,
ρ = 0.025, 8×8 tiles, contrast threshold C = 0.2. A larger ε_t trades timing accuracy for speed; for
real-sensor statistics 250 µs is sufficient (Sec. 4.4 of the paper).

## 4. Training

EvRoot itself has no learned parameters. Training happens in three places:

| what | script |
|---|---|
| Gaussian reconstruction of the M3ED sequences (gsplat v1.3.0 reference trainer, 30k steps; frames near the evaluation windows are excluded) | `scripts/train/reconstruct_m3ed.sh` (also called by `scripts/download_m3ed.sh`) |
| per-window refinement of the M3ED scenes (pose spline, appearance, static/dynamic candidate; the window and ±100 ms are never seen) | stages `refine` and `select` of `scripts/reproduce/20_m3ed.sh` |
| optical-flow U-Net on simulated events (5 seeds per simulator) | stage `train` of `scripts/reproduce/30_optical_flow.sh` |

The PandaSet and nuScenes scenes were reconstructed with [OmniRe](https://github.com/ziyc/drivestudio)
(default configuration); the training configuration is stored next to each checkpoint.

## 5. Reproducing the paper

Every experiment has one script. Scripts are resumable (finished cells are skipped, so a script can be
rerun after an interruption) and shard the work over the GPUs in `GPUS` (default: all visible GPUs).

```bash
bash scripts/reproduce/00_check.sh           # unit tests, baselines, assets, one smoke cell (~20 min)
bash scripts/reproduce/10_synthetic.sh       # Table 1 (timing accuracy) and Table 2 (ablation)
bash scripts/reproduce/11_frontier.sh        # Fig. 4 (accuracy–cost frontier); exclusive GPU
bash scripts/reproduce/12_calibration.sh     # supplement: realized error vs. tolerance
bash scripts/reproduce/20_m3ed.sh            # Table 3, Fig. 6 (real M3ED recordings)
bash scripts/reproduce/30_optical_flow.sh    # Fig. 7 (sim-to-real optical flow)
bash scripts/reproduce/40_long_sequences.sh  # Fig. 8 (16 complete scenes, 0.5 s and 5 s)
bash scripts/reproduce/90_tables.sh          # collect all tables in outputs/tables/
# or everything in order:
bash scripts/reproduce/all.sh
```

| script | data | protocol |
|---|---|---|
| `10_synthetic.sh` | PandaSet | 8 scenes × 4 windows of 20 ms × 3 motion types (ego, actor, both) × 2 resolutions (128×96, 346×260); reference: independent dense rendering every 3.9 µs, phase-shifted against all method grids; per-pixel, per-polarity matching, F1 at 5/10/31.25/62.5 µs |
| `11_frontier.sh` | PandaSet | 8 ego+actor windows at 346×260, every method on the same exclusive GPU, 3 timed repeats |
| `12_calibration.sh` | PandaSet | 4 frontier windows against a 4× finer reference (0.98 µs) |
| `20_m3ed.sh` | M3ED | horse and rittenhouse at 1280×720, 12 windows of 50 ms each, 3 phase seeds, TIDES metrics |
| `30_optical_flow.sh` | M3ED | train on penno + horse (simulated), test on real rittenhouse events with LiDAR flow, 5 seeds |
| `40_long_sequences.sh` | PandaSet + nuScenes | 16 complete scenes, 0.5 s and 5 s |

Scenes, windows, seeds and all parameters are fixed in `experiments/configs/` and were registered before the
experiments. Each result cell stores a signature of its parameters, configuration, assets and code version
and is never resumed from a cell with a different signature. Runs from a modified git worktree are refused
unless `ALLOW_DIRTY=1` is set (they are then marked as non-formal). Results go to `outputs/`.

Useful variables: `GPUS="0 1 2 3"`, `STAGES="..."` (run a subset of the stages listed at the top of each
script), `RETRY_FAILED=1`, `EVROOT_ENV=<conda env>`.

### Configuration layout

The experiment configs are grouped by the protocol stage that introduced them; later stages reuse the
outputs of earlier ones (for example, the dense references), which the scripts handle automatically.

| folder | contents |
|---|---|
| `experiments/configs/paper_r5/` | synthetic main comparison, ablation, long sequences, M3ED inputs and simulated events for the optical-flow task |
| `experiments/configs/paper_r6/` | TIDES and v2e-HDR rows, frontier, full-resolution M3ED, optical flow |
| `experiments/configs/paper_r7/` | TIDES emission-gate variants, M3ED tolerance sweep and scene fidelity |

### Baselines

| method | implementation |
|---|---|
| frame-driven simulation (1–64 kHz), fixed-step Hermite | `evroot/baselines/`, on the shared renderer with float frames |
| ESIM | official `esim_torch` ([uzh-rpg/rpg_vid2e](https://github.com/uzh-rpg/rpg_vid2e), GPL-3.0), fetched by `setup_baselines.sh` |
| v2e | [SensorsINI/v2e](https://github.com/SensorsINI/v2e) (MIT), vendored in `third_party/v2e` |
| DVS-Voltmeter | [Lynn0306/DVS-Voltmeter](https://github.com/Lynn0306/DVS-Voltmeter) (MIT), vendored in `third_party/DVS-Voltmeter` |
| TIDES | re-implementation on the shared renderer, `experiments/baselines/tides` (no official code at the time of writing) |

All simulators consume the same Gaussian scenes, so differences come only from how event times are obtained.

## 6. Tests

```bash
conda activate evroot
python -m pytest tests -q          # GPU tests are marked with "cuda"
```

## Acknowledgements

The renderer builds on [gsplat](https://github.com/nerfstudio-project/gsplat), the driving scenes were
reconstructed with [OmniRe / drivestudio](https://github.com/ziyc/drivestudio), and the real-event
experiments use [M3ED](https://m3ed.io/). We thank the authors of v2e, ESIM, DVS-Voltmeter and TIDES.

## License

The code in this repository is released under the [MIT License](LICENSE). Vendored and fetched third-party
code keeps its own license. The released scene assets are derived from PandaSet and nuScenes and are subject
to their licenses.
