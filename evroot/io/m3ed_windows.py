"""M3ED manifests with an optional registry of additional evaluation windows.

If EVENTGS_M3ED_WINDOW_REGISTRY points to a JSON file {sequence: [{"id","start_us","end_us",
"start_s","end_s"}, ...]}, the manifest's 'windows' list is REPLACED by the registry list for
that sequence (the registry must contain the original windows unchanged).  All consumers
(trajectory preparation, clip refinement and its event-exclusion intervals, comparison,
aggregation) then use the same set, so events of every registered window and its margin are
excluded from training.  Without the variable the processed manifest is returned unchanged.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def manifest_path(sequence: str) -> Path:
    return ROOT / 'data/processed/m3ed' / sequence / 'manifest.json'


def load_manifest(sequence: str) -> dict:
    m = json.loads(manifest_path(sequence).read_text())
    reg = os.environ.get('EVENTGS_M3ED_WINDOW_REGISTRY')
    if reg:
        p = Path(reg); p = p if p.is_absolute() else ROOT / p
        table = json.loads(p.read_text())
        if sequence in table:
            orig = {w['id']: w for w in m['windows']}
            new = table[sequence]
            for w in new:
                if w['id'] in orig and (abs(orig[w['id']]['start_s'] - w['start_s']) > 1e-9 or abs(orig[w['id']]['end_s'] - w['end_s']) > 1e-9):
                    raise ValueError(f'registry changes the original window {sequence}/{w["id"]}')
            missing = set(orig) - {w['id'] for w in new}
            if missing:
                raise ValueError(f'registry for {sequence} drops original windows {sorted(missing)}')
            m = dict(m, windows=new, window_registry=str(p))
    return m
