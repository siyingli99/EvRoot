#!/usr/bin/env python3
"""Write the round-6 M3ED window registry (deterministic, from the processed manifests only).

Same rule as experiments/scripts/prepare_m3ed.py (50 ms window centred at a fraction of the common
event/pose coverage); the original windows w0..w3 (fractions .2 .4 .6 .8) are kept and eight
windows e1..e8 at fractions .1 .3 .5 .7 .9 .15 .45 .75 are added.  No event data are read.
"""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
FRACTIONS = {'w0': .2, 'w1': .4, 'w2': .6, 'w3': .8, 'e1': .1, 'e2': .3, 'e3': .5, 'e4': .7, 'e5': .9, 'e6': .15, 'e7': .45, 'e8': .75}


def windows(m):
    lo, hi = m['common_coverage_us']; dur = hi - lo; origin = m['origin_us']; out = []
    for wid, f in FRACTIONS.items():
        c = lo + int(dur * f); s = max(lo, c - 25000); e = min(hi, s + 50000)
        out.append(dict(id=wid, fraction=f, start_us=s, end_us=e, start_s=(s - origin) * 1e-6, end_s=(e - origin) * 1e-6))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--sequences', nargs='+', default=['car_urban_day_rittenhouse', 'car_urban_day_horse'])
    ap.add_argument('--output', type=Path, default=ROOT / 'experiments/configs/paper_r6/m3ed_windows_r6.json')
    a = ap.parse_args()
    table = {}
    for s in a.sequences:
        m = json.loads((ROOT / 'data/processed/m3ed' / s / 'manifest.json').read_text())
        w = windows(m)
        for x in m['windows']:          # the original windows must be reproduced exactly
            y = next(v for v in w if v['id'] == x['id'])
            assert abs(y['start_s'] - x['start_s']) < 1e-9 and abs(y['end_s'] - x['end_s']) < 1e-9, (s, x, y)
        table[s] = w
    a.output.write_text(json.dumps(table, indent=1) + '\n'); print(a.output)


if __name__ == '__main__':
    main()
