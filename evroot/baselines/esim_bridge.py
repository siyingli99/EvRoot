"""Run the official esim_torch API and attest every input, including empty streams."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
import esim_torch


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--frames', type=Path, required=True)
    p.add_argument('--timestamps', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cp', type=float, required=True)
    p.add_argument('--cn', type=float, required=True)
    p.add_argument('--epsilon', type=float, default=1e-5)
    a=p.parse_args()
    images=sorted(a.frames.glob('*.png'))
    times=np.atleast_1d(np.loadtxt(a.timestamps, dtype=np.float64))
    if len(images)<2 or len(images)!=len(times) or not np.all(np.isfinite(times)) or not np.all(np.diff(times)>0):
        raise ValueError('ESIM requires >=2 valid frames and one strictly increasing timestamp per frame')
    stamps=np.rint((times-times[0])*1e9).astype(np.int64)
    if not np.all(np.diff(stamps)>0):
        raise ValueError('ESIM timestamps collapse at nanosecond precision')
    simulator=esim_torch.ESIM(a.cn,a.cp,0)
    chunks={k:[] for k in ('x','y','t','p')}
    shape=None
    for path, timestamp in zip(images,stamps):
        image=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
        if image is None or (shape is not None and image.shape!=shape):
            raise ValueError(f'Unreadable or inconsistent ESIM frame: {path}')
        shape=image.shape
        signal=torch.from_numpy(np.log(image.astype('float32')/255+a.epsilon)).cuda()
        events=simulator.forward(signal,torch.tensor(int(timestamp),dtype=torch.int64,device='cuda'))
        if events is not None:
            for k in chunks: chunks[k].append(events[k].cpu().numpy())
    a.output.mkdir(exist_ok=True,parents=True)
    output={k:np.concatenate(v) if v else np.empty(0,dtype=np.int64) for k,v in chunks.items()}
    np.savez_compressed(a.output/'events.npz',**output)
    (a.output/'completion.json').write_text(json.dumps(dict(status='complete',frames_read=len(images),
        events=len(output['t']),shape=shape,log_epsilon=a.epsilon,time_origin=float(times[0])))+'\n')


if __name__=='__main__':main()
