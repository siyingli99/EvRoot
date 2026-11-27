#!/bin/bash
# Regenerate every summary table from saved results (CPU only) and collect them in outputs/tables/.
source "$(dirname "$0")/../_common.sh"
export CUDA_VISIBLE_DEVICES=
S=experiments/scripts/paper_r5/synthetic.py
$PY $S summary || true
$PY $S summary --config experiments/configs/paper_r6/synthetic_r6.yaml || true
$PY $S summary --config experiments/configs/paper_r7/synthetic_r7.yaml || true
$PY experiments/scripts/paper_r5/m3ed.py summary --config experiments/configs/paper_r6/m3ed_r6.yaml || true
$PY experiments/scripts/paper_r7/m3ed_r7.py summary || true
$PY experiments/scripts/sim2real_flow.py summary --config experiments/configs/paper_r6/sim2real_flow.yaml || true
$PY experiments/scripts/paper_r7/cost_table.py || true
mkdir -p outputs/tables
cp -f outputs/synthetic/r7/summary.md          outputs/tables/table1_synthetic.md       2>/dev/null || true
cp -f outputs/synthetic/r6/summary.md          outputs/tables/fig4_frontier.md          2>/dev/null || true
cp -f outputs/synthetic/r5/summary.md          outputs/tables/table2_ablation_base.md   2>/dev/null || true
cp -f outputs/m3ed/r7/summary_full.md          outputs/tables/table3_m3ed.md            2>/dev/null || true
cp -f outputs/sim2real_flow/r6/summary.md      outputs/tables/fig7_optical_flow.md      2>/dev/null || true
cp -f outputs/calibration/summary.md           outputs/tables/supp_calibration.md       2>/dev/null || true
cp -f outputs/cost_table.md                    outputs/tables/cost_table.md             2>/dev/null || true
ls -la outputs/tables
