#!/usr/bin/env python3
"""Convert a COLMAP text model (cameras.txt, images.txt, points3D.txt) to the binary format.

The gsplat reference trainer parses COLMAP models with pycolmap (rmbrualla fork), whose text reader
does not work under Python 3, so scripts/train/reconstruct_m3ed.sh converts the model written by
experiments/scripts/prepare_m3ed.py to binary first.

  python tools/colmap_text_to_binary.py IN_SPARSE_DIR OUT_SPARSE_DIR [--rgb-images IN_IMAGES OUT_IMAGES]

--rgb-images writes 3-channel copies of the (grayscale) M3ED frames, which the trainer expects.
"""
from __future__ import annotations

import argparse
import struct
from pathlib import Path

CAMERA_MODELS = {  # name -> (model id, number of parameters)
    'SIMPLE_PINHOLE': (0, 3), 'PINHOLE': (1, 4), 'SIMPLE_RADIAL': (2, 4), 'RADIAL': (3, 5),
    'OPENCV': (4, 8), 'OPENCV_FISHEYE': (5, 8), 'FULL_OPENCV': (6, 12), 'FOV': (7, 5),
    'SIMPLE_RADIAL_FISHEYE': (8, 4), 'RADIAL_FISHEYE': (9, 5), 'THIN_PRISM_FISHEYE': (10, 12),
}


def _lines(path: Path):
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith('#'):
            yield line


def _point_id(token: str) -> int:
    value = int(token)
    return -1 if value < 0 or value >= 2 ** 63 else value      # 2^64-1 is COLMAP's "no 3D point"


def convert_cameras(src: Path, dst: Path) -> int:
    cams = [line.split() for line in _lines(src)]
    with dst.open('wb') as f:
        f.write(struct.pack('<Q', len(cams)))
        for c in cams:
            model_id, n = CAMERA_MODELS[c[1]]
            params = [float(v) for v in c[4:]]
            if len(params) != n:
                raise ValueError(f'camera {c[0]}: {c[1]} needs {n} parameters, got {len(params)}')
            f.write(struct.pack('<iiQQ', int(c[0]), model_id, int(c[2]), int(c[3])))
            f.write(struct.pack(f'<{n}d', *params))
    return len(cams)


def convert_images(src: Path, dst: Path) -> int:
    # images.txt: two lines per image; the second (2D points) may be empty, so read raw lines.
    raw = [line.rstrip('\n') for line in src.read_text().splitlines() if not line.startswith('#')]
    while raw and not raw[-1].strip():
        raw.pop()
    if len(raw) % 2:
        raw.append('')
    with dst.open('wb') as f:
        f.write(struct.pack('<Q', len(raw) // 2))
        for head, pts in zip(raw[0::2], raw[1::2]):
            h = head.split()
            f.write(struct.pack('<i7di', int(h[0]), *(float(v) for v in h[1:8]), int(h[8])))
            f.write(' '.join(h[9:]).encode() + b'\x00')
            p = pts.split()
            n = len(p) // 3
            f.write(struct.pack('<Q', n))
            for i in range(n):
                f.write(struct.pack('<ddq', float(p[3 * i]), float(p[3 * i + 1]), _point_id(p[3 * i + 2])))
    return len(raw) // 2


def convert_points(src: Path, dst: Path) -> int:
    count = 0
    with dst.open('wb') as f:
        f.write(struct.pack('<Q', 0))
        for line in _lines(src):
            v = line.split()
            track = v[8:]
            f.write(struct.pack('<Q3d3Bd', int(v[0]), float(v[1]), float(v[2]), float(v[3]),
                                int(v[4]), int(v[5]), int(v[6]), float(v[7])))
            f.write(struct.pack('<Q', len(track) // 2))
            for i in range(len(track) // 2):
                f.write(struct.pack('<ii', int(track[2 * i]), int(track[2 * i + 1])))
            count += 1
        f.seek(0)
        f.write(struct.pack('<Q', count))
    return count


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('src', type=Path)
    ap.add_argument('dst', type=Path)
    ap.add_argument('--rgb-images', nargs=2, type=Path, metavar=('IN', 'OUT'))
    a = ap.parse_args()
    a.dst.mkdir(parents=True, exist_ok=True)
    n_c = convert_cameras(a.src / 'cameras.txt', a.dst / 'cameras.bin')
    n_i = convert_images(a.src / 'images.txt', a.dst / 'images.bin')
    n_p = convert_points(a.src / 'points3D.txt', a.dst / 'points3D.bin')
    print(f'{a.dst}: {n_c} cameras, {n_i} images, {n_p} points')
    if a.rgb_images:
        rgb_copies(*a.rgb_images)
    return 0


def rgb_copies(src: Path, dst: Path) -> None:
    import numpy as np
    from PIL import Image
    files = sorted(p for p in src.rglob('*') if p.suffix.lower() in ('.png', '.jpg', '.jpeg'))
    for p in files:
        out = dst / p.relative_to(src)
        if out.is_file():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        img = np.asarray(Image.open(p))
        if img.ndim == 2:
            img = np.repeat(img[..., None], 3, axis=2)
        Image.fromarray(img[..., :3]).save(out)
    print(f'{dst}: {len(files)} RGB images')


if __name__ == '__main__':
    raise SystemExit(main())
