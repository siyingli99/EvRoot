#!/bin/bash
# Baseline simulators used in the paper experiments (not needed for EvRoot itself).
#   v2e, DVS-Voltmeter : vendored in third_party/ (MIT), nothing to do
#   ESIM               : official esim_torch from uzh-rpg/rpg_vid2e, built into third_party/envs/esim
#                        (a venv on top of the evroot env, so the main env is not modified)
#   TIDES              : our re-implementation in experiments/baselines/tides, installed into the evroot env
source "$(dirname "$0")/_common.sh"
RPG_COMMIT=ecbb11a          # uzh-rpg/rpg_vid2e commit used in the paper

banner "ESIM (esim_torch)"
if [ ! -d third_party/rpg_vid2e/.git ]; then
  git clone https://github.com/uzh-rpg/rpg_vid2e.git third_party/rpg_vid2e
fi
git -C third_party/rpg_vid2e checkout -q $RPG_COMMIT
if [ ! -x third_party/envs/esim/bin/python ]; then
  $PY -m venv --system-site-packages third_party/envs/esim
fi
third_party/envs/esim/bin/python -m pip install -q pybind11
third_party/envs/esim/bin/python -m pip install -q --no-build-isolation ./third_party/rpg_vid2e/esim_torch
third_party/envs/esim/bin/python -c "import esim_torch; print('esim_torch ok')"

banner "TIDES (re-implementation)"
bash experiments/baselines/tides/setup_env.sh "$PY"

banner "check"
$PY experiments/scripts/check_baselines.py --require esim
