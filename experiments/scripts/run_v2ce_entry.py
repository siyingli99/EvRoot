#!/usr/bin/env python3
"""Seed V2CE and execute its official command-line script reproducibly."""
from __future__ import annotations

import argparse
import os
import runpy
import sys
from pathlib import Path


def guard_empty_debug_reductions(module):
    """Pinned upstream eagerly evaluates debug max/min on empty samples.

    Replace only debug statements, leaving the public model and statistical
    sampler untouched. Keeping pass statements also retains guarded blocks.
    """
    import inspect
    source=inspect.getsource(module.sample_voxel_statistical)
    lines=source.splitlines();replaced=0
    for index,line in enumerate(lines):
        if 'logger.debug(f"' in line and ('torch.max(' in line or 'torch.min(' in line):
            lines[index]=line[:len(line)-len(line.lstrip())]+'pass  # Empty-tensor-safe debug compatibility'
            replaced+=1
    if replaced!=8:
        raise RuntimeError(f'Unexpected V2CE sampler version: expected 8 debug reductions, found {replaced}')
    exec(compile('\n'.join(lines)+'\n',module.__file__,'exec'),vars(module))


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--seed", type=int, default=42)
    known, remaining = parser.parse_known_args()
    repository = Path(known.repository).resolve()
    os.chdir(repository)
    sys.path.insert(0, str(repository))
    import numpy as np
    import torch
    from scripts import LDATI
    guard_empty_debug_reductions(LDATI)

    np.random.seed(known.seed)
    torch.manual_seed(known.seed)
    torch.cuda.manual_seed_all(known.seed)
    sys.argv = [str(repository / "v2ce.py"), *remaining]
    runpy.run_path(str(repository / "v2ce.py"), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
