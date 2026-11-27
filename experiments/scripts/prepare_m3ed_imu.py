#!/usr/bin/env python3
"""Prepare a separate shared gyro-densified M3ED trajectory; preserve originals."""
from __future__ import annotations
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import h5py
import numpy as np
import torch
from evroot.adapters.imu_trajectory import densify_with_gyro,densify_translation_with_acceleration
from evroot.adapters.motion_bundle import MotionBundle, invert_se3_batch
from evroot.io.m3ed import read_event_calibration


def invalid_imu_packets(raw_ts, omega, accel=None):
    """Boolean mask of M3ED IMU packets that carry no measurement (int64-min stamp or non-finite values)."""
    raw_ts = np.asarray(raw_ts).reshape(-1)
    bad = (raw_ts == np.iinfo(np.int64).min) | ~np.isfinite(np.asarray(omega, dtype=np.float64)).all(axis=1)
    if accel is not None:
        bad |= ~np.isfinite(np.asarray(accel, dtype=np.float64)).all(axis=1)
    return bad


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sequence', required=True)
    p.add_argument('--window', default='w2')
    p.add_argument('--context-s', type=float, default=1.6)
    p.add_argument('--raw-file', type=Path)
    p.add_argument('--source-poses',choices=('processed','native'),default='processed',
        help='native restores FP64 pose_gt before gyro densification; does not overwrite processed data')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--accelerometer',action='store_true',help='Diagnostic endpoint-constrained translation from measured acceleration')
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(f'Choose a new trajectory directory: {args.output}')
    if args.context_s <= .4:
        raise ValueError('Need a positive clip context longer than the scored window')
    folder = ROOT/'data/processed/m3ed'/args.sequence
    from evroot.io.m3ed_windows import load_manifest
    manifest = load_manifest(args.sequence)
    interval = next(w for w in manifest['windows'] if w['id'] == args.window)
    center = (interval['start_s']+interval['end_s'])/2
    original = MotionBundle.load(folder/'trajectory')
    raw = args.raw_file or ROOT/'data/raw/m3ed'/args.sequence/f'{args.sequence}_data.h5'
    if args.source_poses=='native':
        pose_file=ROOT/'data/raw/m3ed'/args.sequence/f'{args.sequence}_pose_gt.h5'
        with h5py.File(pose_file,'r') as f:
            native_times=(np.asarray(f['ts']).reshape(-1).astype(np.float64)-int(manifest['origin_us']))*1e-6
            native_w2c=np.asarray(f['Cn_T_C0'],dtype=np.float64)
        selected=np.searchsorted(native_times,original.times.numpy())
        if np.any(selected>=len(native_times)) or not np.allclose(native_times[selected],original.times.numpy(),rtol=0,atol=1e-8):
            raise ValueError('Native pose_gt timestamps do not match the packaged trajectory')
        c2w=torch.from_numpy(np.linalg.inv(native_w2c[selected]))
        calibration=read_event_calibration(raw)
        original=replace(original,c2w=c2w,w2c=invert_se3_batch(c2w),
            intrinsics=torch.from_numpy(calibration.K),
            metadata={**original.metadata,'intrinsics_convention':'opencv'},
            source='M3ED native float64 pose_gt',source_path=str(pose_file))
    times = original.times.numpy()
    left = max(0, np.searchsorted(times, center-args.context_s/2)-1)
    right = min(len(times), np.searchsorted(times, center+args.context_s/2)+1)
    times = times[left:right]
    with h5py.File(raw, 'r') as f:
        raw_ts = np.asarray(f['ovc/imu/ts']).reshape(-1)
        omega_all = np.asarray(f['ovc/imu/omega'], dtype=np.float64)
        accel_all = np.asarray(f['ovc/imu/accel'], dtype=np.float64) if args.accelerometer else None
        # M3ED contains invalid IMU packets (timestamp = int64 min, NaN angular
        # rate).  They are dropped -- never interpolated or repaired -- and
        # counted.  A context without invalid packets gives bit-identical output.
        invalid = invalid_imu_packets(raw_ts, omega_all, accel_all)
        keep = np.flatnonzero(~invalid)
        stamps_all = (raw_ts[keep].astype(np.float64)-int(manifest['origin_us']))*1e-6
        if np.any(np.diff(stamps_all) <= 0):
            raise ValueError('valid IMU timestamps are not strictly increasing; refusing to reorder')
        lo = max(0, np.searchsorted(stamps_all, times[0])-1)
        hi = min(len(stamps_all), np.searchsorted(stamps_all, times[-1])+1)
        # invalid packets that fall inside the used context (between the kept neighbours)
        lo_raw, hi_raw = keep[lo], keep[hi-1]
        dropped = np.flatnonzero(invalid[lo_raw:hi_raw+1]) + lo_raw
        stamps = stamps_all[lo:hi]
        ts, poses, info = densify_with_gyro(times, original.c2w[left:right].numpy(), stamps,
            omega_all[keep][lo:hi], np.asarray(f['ovc/imu/calib/T_to_prophesee_left']))
        if len(dropped):
            info['imu_invalid_packets_dropped'] = dict(count=int(len(dropped)), raw_indices=dropped.tolist(),
                file_total_invalid=int(invalid.sum()), file_total_packets=int(len(raw_ts)),
                policy='dropped; neighbouring valid samples are interpolated by the unchanged gyro integrator')
        if args.accelerometer:
            poses,translation_info=densify_translation_with_acceleration(times,original.c2w[left:right].numpy(),ts,poses,
                stamps,accel_all[keep][lo:hi],np.asarray(f['ovc/imu/calib/T_to_prophesee_left']))
            info['acceleration_translation']=translation_info
            if translation_info['offset_norm_mps2']>20 or translation_info['translation_residual_m_max']>.05:
                raise ValueError(f'Acceleration correction outside diagnostic plausibility bounds: {translation_info}')
    c2w = torch.from_numpy(poses)
    bundle = replace(original, times=torch.from_numpy(ts), c2w=c2w, w2c=invert_se3_batch(c2w),
        frame_dt=float(np.median(np.diff(ts))), source='m3ed_gt_with_endpoint_constrained_gyro'+('_accel' if args.accelerometer else ''),
        source_path=str(raw), metadata={**original.metadata, **info, 'window':args.window,
            'original_trajectory':str(folder/'trajectory'), 'shared_by_all_simulators':True})
    bundle.save(args.output)
    # Preserve and verify the dense FP64 poses, including their endpoints.
    ids = np.searchsorted(ts, times)
    endpoint_error = float((bundle.c2w[ids]-original.c2w[left:right]).abs().max())
    if endpoint_error != 0:
        raise RuntimeError(f'Coarse pose endpoint changed: {endpoint_error}')
    print(json.dumps(dict(output=str(args.output), endpoint_max_error=endpoint_error, **info), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
