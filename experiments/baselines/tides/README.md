# TIDES (re-implementation)

Re-implementation of the event generator of *TIDES: Time-Derivative Event Simulation via Deformable
Reconstruction* (arXiv:2606.02058), used as a baseline in the EvRoot experiments. The official code
had not been released when the experiments were run, so the generator was re-implemented from Sec. 3
of the paper.

- **Input.** The same continuous-time renderer output that every simulator in the benchmark consumes:
  log brightness L, its time derivative, transmittance and its derivative, contributor count. As in the
  TIDES evaluation protocol, all methods share the renderer; frame-driven baselines sample frames at a
  fixed rate and stepping methods query only at the times they choose.
- **Crossings.** Linear model (Eqs. 16–17), several events per step; optional quadratic model using the
  next render.
- **Step size.** Fixed (the 10× query rate of the paper) or adaptive (risk score of Eq. 18: coverage,
  contributor count, |α̇|).
- **Emission gate.** No events where b < b_min. The variants `tidesb`, `tidesn` and `tidesnc` evaluate
  the gate at either step end, switch it off, or switch it off and add a catch-up of missed crossings.
- **Unspecified constants** (risk weights 1/3, κ_min = 0.1, quantile 0.99, b_min = 1e-3, at most 64 events
  per pixel and step) were fixed before any experiment; see `tides_sim/solver.py` and
  `experiments/configs/paper_r6/tides.yaml`.

Installation is part of `scripts/setup_baselines.sh` (it installs `tides_sim` into the `evroot`
environment). To use a separate interpreter instead, set `EVENTGS_TIDES_PYTHON=/path/to/python`.
