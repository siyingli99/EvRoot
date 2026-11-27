#!/usr/bin/env python3
"""Run a list of shell commands on a set of GPUs, one command per GPU at a time.

  python experiments/scripts/paper_r5/gpu_queue.py --gpus 0 1 2 3 --jobs jobs.txt --logs outputs/logs/r5/synthetic
Each non-empty, non-# line of jobs.txt is one command; it runs with CUDA_VISIBLE_DEVICES
set to one GPU.  A finished command writes <log>.done (exit code); rerunning the queue
skips commands whose .done says 0, so the queue itself is resumable.
``{gpu}`` inside a command is replaced by the physical GPU id.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--gpus', nargs='+', required=True)
    ap.add_argument('--jobs', type=Path, required=True)
    ap.add_argument('--logs', type=Path, required=True)
    ap.add_argument('--per-gpu', type=int, default=1, help='concurrent commands per GPU (keep 1 for timing runs)')
    a = ap.parse_args()
    cmds = [l.strip() for l in a.jobs.read_text().splitlines() if l.strip() and not l.strip().startswith('#')]
    a.logs.mkdir(parents=True, exist_ok=True)
    todo = []
    for i, c in enumerate(cmds):
        tag = f'{i:03d}_' + hashlib.sha1(c.encode()).hexdigest()[:8]
        done = a.logs / f'{tag}.done'
        if done.is_file() and done.read_text().strip() == '0':
            print(f'[skip] {c}'); continue
        todo.append((tag, c))
    slots = [g for g in a.gpus for _ in range(a.per_gpu)]
    running = {}
    failed = 0
    while todo or running:
        free = [g for g in slots if list(running.values()).count(g) < slots.count(g)]
        while todo and free:
            g = free.pop(0); tag, c = todo.pop(0)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
            log = open(a.logs / f'{tag}.log', 'w')
            log.write(f'# gpu {g}\n# {c}\n'); log.flush()
            p = subprocess.Popen(c.replace('{gpu}', str(g)), shell=True, env=env, stdout=log, stderr=subprocess.STDOUT)
            running[p] = g; p._tag = tag; p._cmd = c; p._log = log
            print(f'[start gpu {g}] {c}', flush=True)
            free = [g2 for g2 in slots if list(running.values()).count(g2) < slots.count(g2)]
        time.sleep(5)
        for p in list(running):
            rc = p.poll()
            if rc is None: continue
            g = running.pop(p); p._log.close()
            (a.logs / f'{p._tag}.done').write_text(str(rc))
            failed += int(rc != 0)
            print(f'[{"ok" if rc == 0 else "FAIL " + str(rc)} gpu {g}] {p._cmd}', flush=True)
    print(f'queue finished, {failed} failed command(s); logs in {a.logs}')
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
