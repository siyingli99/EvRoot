"""Shared infrastructure for the round-5 formal experiments (experiments/scripts/paper_r5).

Every formal entry point uses the helpers here so that
  * asset paths come from experiments/configs/paper_r5/paths.yaml (overridable by
    environment variables), never from machine-specific absolute paths;
  * each result cell carries a content signature (cell spec + config files +
    code fingerprint + git commit). Resuming reuses a cell only when the
    signature matches; a mismatch aborts instead of silently mixing protocols;
  * a cell directory is written by exactly one process (O_EXCL lock file);
  * interrupted cells are archived (renamed), never deleted;
  * formal runs require a clean git worktree (``--allow-dirty`` marks a run
    as non-formal in every result it writes).
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

PATHS_FILE = ROOT / 'experiments/configs/paper_r5/paths.yaml'


# ------------------------------------------------------------------ paths ----
def load_paths() -> Dict[str, Any]:
    """Asset roots. Environment variables override the YAML:
    EVENTGS_M3ED_RAW_ROOT, EVENTGS_M3ED_RAW_<SEQUENCE upper> (one H5 file)."""
    cfg = yaml.safe_load(PATHS_FILE.read_text()) if PATHS_FILE.is_file() else {}
    cfg.setdefault('m3ed_raw_root', 'data/raw/m3ed')
    cfg.setdefault('m3ed_raw_files', {})
    cfg['m3ed_raw_root'] = os.environ.get('EVENTGS_M3ED_RAW_ROOT', cfg['m3ed_raw_root'])
    return cfg


def _abs(path) -> Path:
    path = Path(os.path.expandvars(os.path.expanduser(str(path))))
    return path if path.is_absolute() else ROOT / path


def m3ed_raw_h5(sequence: str) -> Path:
    cfg = load_paths()
    env = os.environ.get('EVENTGS_M3ED_RAW_' + sequence.upper())
    if env:
        return _abs(env)
    if sequence in (cfg.get('m3ed_raw_files') or {}):
        return _abs(cfg['m3ed_raw_files'][sequence])
    return _abs(cfg['m3ed_raw_root']) / sequence / f'{sequence}_data.h5'


def m3ed_pcd(sequence: str) -> Path:
    cfg = load_paths()
    return _abs(cfg['m3ed_raw_root']) / sequence / f'{sequence}_global.pcd'


def resolve(path) -> Path:
    return _abs(path)


# -------------------------------------------------------------------- git ----
def git_state() -> Dict[str, Any]:
    def run(*args):
        try:
            return subprocess.check_output(['git', *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:  # noqa: BLE001
            return ''
    status = run('status', '--porcelain', '--untracked-files=no')
    return dict(commit=run('rev-parse', 'HEAD') or 'unknown', dirty=bool(status))


def require_clean(allow_dirty: bool) -> Dict[str, Any]:
    state = git_state()
    if state['dirty'] and not allow_dirty:
        raise SystemExit('Formal run requires a clean git worktree (tracked files). Commit the patch first, '
                         'or pass --allow-dirty for a NON-formal development run.')
    state['formal'] = not state['dirty']
    return state


# -------------------------------------------------------------- signature ----
_DIGESTS: Dict[Any, str] = {}


def file_digest(path: Path) -> str:
    st = os.stat(path)
    if st.st_size < (64 << 20):          # small files (configs, manifests) are always re-hashed
        return _digest(path)
    key = (str(Path(path).resolve()), st.st_size, st.st_mtime_ns)   # large checkpoints: memoised per process
    if key in _DIGESTS:
        return _DIGESTS[key]
    _DIGESTS[key] = _digest(path)
    return _DIGESTS[key]


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def code_fingerprint(extra: Sequence[Path] = ()) -> str:
    from evroot.evaluation.provenance import content_fingerprint
    return content_fingerprint(ROOT, [p for p in extra if Path(p).is_file()])


def signature(spec: Dict[str, Any], files: Sequence[Path] = (), code: Optional[str] = None) -> str:
    """sha256 over the canonical cell spec, the content of ``files`` and the
    code fingerprint (all evroot/scripts sources + baseline sources)."""
    h = hashlib.sha256()
    h.update(json.dumps(spec, sort_keys=True, default=str).encode())
    for f in sorted(str(p) for p in files):
        p = Path(f)
        h.update(f.encode() + b'\0' + (file_digest(p).encode() if p.is_file() else b'missing'))
    h.update((code if code is not None else code_fingerprint()).encode())
    return h.hexdigest()


# ------------------------------------------------------------------ cells ----
def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f'.tmp{os.getpid()}')
    tmp.write_text(json.dumps(data, indent=2, default=float, allow_nan=True) + '\n')
    os.replace(tmp, path)


def shard(items: List[Any], index: int, count: int) -> List[Any]:
    if count <= 0 or not 0 <= index < count:
        raise SystemExit('require 0 <= shard-index < shard-count')
    return [x for i, x in enumerate(items) if i % count == index]


def cell_status(cell: Path, sig: str) -> str:
    """'complete' (same signature), 'failed', 'absent', 'partial'; raises when a COMPLETE
    result carries a different signature (see experiments/scripts/paper_r5/migrate_signatures.py)."""
    result = cell / 'result.json'
    if not result.is_file():
        return 'partial' if cell.exists() and any(cell.iterdir()) else 'absent'
    prior = json.loads(result.read_text())
    if prior.get('status') != 'complete':
        return prior.get('status', 'unknown')          # a failure is not a result: may be retried under new code
    if prior.get('signature') != sig:
        raise SystemExit(f'{cell}: existing result has a different signature (config/code/assets changed). '
                         'Use a NEW output root for a new protocol; old results are kept as they are.')
    return prior.get('status', 'unknown')


def archive(cell: Path, reason: str) -> Optional[Path]:
    """Rename an interrupted/failed cell directory (never delete it)."""
    if not cell.exists():
        return None
    target = cell.with_name(cell.name + f'.{reason}_{time.strftime("%Y%m%d-%H%M%S")}')
    os.replace(cell, target)
    return target


class CellLock:
    """Exclusive writer for one cell directory (works across processes/nodes on a shared FS)."""

    def __init__(self, cell: Path):
        self.cell = cell
        self.path = cell.parent / f'.{cell.name}.lock'
        self.fd = None

    def __enter__(self):
        self.cell.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            info = self.path.read_text() if self.path.is_file() else ''
            raise BlockingIOError(f'{self.cell} is locked by another job ({info.strip()}). If that job is dead, '
                                  f'remove {self.path} manually after checking.')
        os.write(self.fd, f'{socket.gethostname()} pid={os.getpid()} {time.strftime("%F %T")}\n'.encode())
        return self

    def __exit__(self, *exc):
        if self.fd is not None:
            os.close(self.fd)
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass
        return False


def run_cells(cells: List[Dict[str, Any]], output: Path, worker, *, files, git: Dict[str, Any],
              label=lambda c: c['key'], retry_failed: bool = False) -> int:
    """Generic resumable cell loop. ``worker(cell, cell_dir) -> dict`` writes
    whatever it needs inside cell_dir and returns the result payload.
    ``files`` is a list, or a callable cell -> list (per-cell asset files)."""
    code = code_fingerprint()
    failures = 0
    for i, cell in enumerate(cells):
        cell_dir = output / label(cell)
        sig = signature(cell, files(cell) if callable(files) else files, code)
        lock = CellLock(cell_dir)
        try:
            lock.__enter__()
        except BlockingIOError as e:
            print(f'[locked] {e}', flush=True)
            continue
        try:
            state = cell_status(cell_dir, sig)
            if state == 'complete':
                print(f'[skip] {label(cell)} (complete)', flush=True)
                continue
            if state == 'failed' and not retry_failed:
                print(f'[skip] {label(cell)} (failed earlier; --retry-failed reruns it, the old cell is archived)', flush=True)
                failures += 1
                continue
            if state in ('partial', 'failed', 'unknown'):
                moved = archive(cell_dir, 'interrupted' if state == 'partial' else 'failed')
                print(f'[archive] {label(cell)} -> {moved}', flush=True)
            cell_dir.mkdir(parents=True, exist_ok=True)
            print(f'[cell {i + 1}/{len(cells)}] {label(cell)}', flush=True)
            started = time.time()
            try:
                payload = worker(cell, cell_dir)
                status = 'complete'
            except Exception as e:  # noqa: BLE001
                import traceback
                payload = dict(error=repr(e), traceback=traceback.format_exc())
                status = 'failed'
                failures += 1
                print(f'  FAILED: {e!r}', flush=True)
            write_json(cell_dir / 'result.json', dict(cell=cell, status=status, signature=sig, git=git,
                                                       wall_s=time.time() - started, host=socket.gethostname(), **payload))
        finally:
            lock.__exit__(None, None, None)
    return 1 if failures else 0


def add_common_args(p):
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--shard-count', type=int, default=1)
    p.add_argument('--allow-dirty', action='store_true', help='non-formal development run')
    p.add_argument('--retry-failed', action='store_true')
    p.add_argument('--dry-run', action='store_true', help='print the cell list of this shard and exit')
    return p


# --------------------------------------------------------- inference env ----
def configure_inference_env(settings: Dict[str, Any]) -> None:
    """Environment of experiments/scripts/validate_inference.py, taken from an inference config."""
    r = settings['renderer']
    env = dict(
        EVENTGS_RENDER_PRECISION=r.get('projection_precision', 'mixed'),
        EVENTGS_SUPPORT_POLICY=r.get('support_policy', 'smooth'),
        EVENTGS_ALPHA_EPS=str(r.get('alpha_epsilon', 1e-5)),
        EVENTGS_TRANSMITTANCE_POLICY=str(r.get('transmittance_policy', 'stock')),
        EVENTGS_TRANSMITTANCE_EPS=str(r.get('transmittance_epsilon', 1e-5)),
        EVENTGS_PROJECTION_IMPL=r.get('projection_implementation', 'matmul'),
        EVENTGS_SWEPT_CANDIDATES='1' if r.get('conservative_sparse_candidates') else '0',
        EVENTGS_SPARSE_TILE_INDEX='1' if r.get('sparse_tile_index') else '0',
        EVENTGS_RESIDENT_ACTORS='1' if r.get('resident_actors') else '0',
        EVENTGS_SCENE_DEVICE=r.get('scene_device', 'cpu'),
        EVENTGS_FUSED_PROJECT='1' if r.get('fused_projection') else '0',
        EVENTGS_ACTIVE_DEPTH_SORT='1' if r.get('active_depth_sort') else '0',
        EVENTGS_ASYNC_TRANSFERS='1' if r.get('async_transfers') else '0',
        EVENTGS_GPU_INTERVAL_CONTROL='1' if r.get('fused_interval_control') else '0',
        EVENTGS_DEFER_PRUNED_POTENTIAL='1' if r.get('defer_pruned_potential') else '0',
        EVENTGS_CPU_POSE_BACKEND=r.get('cpu_pose_backend', 'torch'),
        EVENTGS_QUERY_CACHE=r.get('query_cache', 'legacy'),
        EVENTGS_INDEX_OFFSETS=r.get('tile_offsets', 'bincount'),
        EVENTGS_CONTROLLER_INDEX=r.get('controller_indices', 'legacy'),
        EVENTGS_RIGID_CANDIDATES='1' if r.get('rigid_candidate_bounds') else '0',
        EVENTGS_FILTER_LARGE_CANDIDATES='1' if r.get('filter_large_candidates') else '0',
    )
    os.environ.update(env)
    from evroot.renderer.transmittance import transmittance_settings
    transmittance_settings()


def environment_report() -> Dict[str, Any]:
    import torch
    out = dict(torch=torch.__version__, cuda=torch.version.cuda, host=socket.gethostname(),
               cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
               radiometry=os.environ.get('EVENTGS_RADIOMETRY', 'none'))
    if torch.cuda.is_available():
        out['gpu'] = torch.cuda.get_device_name()
    return out


def gpu_busy_report() -> str:
    """Other compute processes on the visible GPU (timing experiments record it)."""
    try:
        return subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader'],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return 'unavailable'
