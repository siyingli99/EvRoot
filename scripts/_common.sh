# Sourced by every script in scripts/. Activates the environment and defines shared helpers.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"

# --- environment -------------------------------------------------------------------------
find_conda() {   # make "conda" available in non-interactive shells
  command -v conda >/dev/null 2>&1 && { eval "$(conda shell.bash hook)"; return 0; }
  local c
  for c in "${CONDA_EXE:-}" "$HOME/miniconda3/bin/conda" "$HOME/anaconda3/bin/conda" "$HOME/miniforge3/bin/conda" \
           "$HOME/mambaforge/bin/conda" /opt/conda/bin/conda; do
    [ -n "$c" ] && [ -x "$c" ] && { eval "$("$c" shell.bash hook)"; return 0; }
  done
  return 1
}
EVROOT_ENV=${EVROOT_ENV:-evroot}               # conda environment created by scripts/setup_env.sh
if [ "${EVROOT_SKIP_ACTIVATE:-0}" != 1 ] && [ "${CONDA_DEFAULT_ENV:-}" != "$EVROOT_ENV" ]; then
  find_conda || { echo "!! conda not found (set EVROOT_SKIP_ACTIVATE=1 to use the current Python)"; exit 1; }
  conda activate "$EVROOT_ENV" 2>/dev/null || { echo "!! conda env '$EVROOT_ENV' not found: run scripts/setup_env.sh first"; exit 1; }
fi
PY=${PY:-python}
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export EVENTGS_RADIOMETRY=${EVENTGS_RADIOMETRY:-none}                         # fixed by the calibration
export EVENTGS_MAX_TILE_INTERSECTIONS=${EVENTGS_MAX_TILE_INTERSECTIONS:-96000000}  # tile budget for 1280x720

# --- GPUs and job queue ------------------------------------------------------------------
# GPUS="0 1 2 3" selects the GPUs used by the experiment queues (default: all visible GPUs).
if [ -z "${GPUS:-}" ]; then
  GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | tr '\n' ' ' | xargs || true)
  GPUS=${GPUS:-0}
fi
LOGS=${LOGS:-outputs/logs}
mkdir -p "$LOGS"
# ALLOW_DIRTY=1: allow runs from a modified git worktree (results are marked as non-formal).
DIRTY=""; [ "${ALLOW_DIRTY:-0}" = 1 ] && DIRTY="--allow-dirty"
# RETRY_FAILED=1: rerun cells that failed before (the old failure is archived).
RF=""; [ "${RETRY_FAILED:-0}" = 1 ] && RF="--retry-failed"

nshards() { echo $(( $(echo $GPUS | wc -w) * ${1:-1} )); }

# run_sharded NAME SHARDS_PER_GPU COMMAND...   splits COMMAND into shards and runs them on $GPUS.
# The queue is resumable: rerunning the script skips finished shards and finished cells.
run_sharded() {
  local name=$1 per=$2; shift 2
  local n; n=$(nshards "$per"); local jobs="$LOGS/jobs_$name.txt"; : > "$jobs"
  for i in $(seq 0 $((n - 1))); do echo "$* --shard-index $i --shard-count $n" >> "$jobs"; done
  $PY experiments/scripts/paper_r5/gpu_queue.py --gpus $GPUS --jobs "$jobs" --logs "$LOGS/$name"
}

banner() { echo; echo "==== $* ===="; }
