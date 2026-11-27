"""Adapter for the unmodified official DVS-Voltmeter EventSim API."""
from __future__ import annotations
import argparse
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
import torch


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--repository',type=Path,required=True)
    p.add_argument('--frames',type=Path,required=True)
    p.add_argument('--timestamps',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gain-scale',type=float,default=1.)
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    sys.path.insert(0,str(a.repository.resolve()))
    from src.simulator import EventSim
    torch.set_num_threads(2)
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    parameters=[.00018*29250*a.gain_scale,20,.0001,1e-7,5e-9,.00001]
    sim=EventSim(SimpleNamespace(SENSOR=SimpleNamespace(K=parameters)),str(a.output),'sequence')
    images=sorted(a.frames.glob('*.png'))
    times=np.atleast_1d(np.loadtxt(a.timestamps,dtype=np.float64))
    stamps=np.rint((times-times[0])*1e6).astype(np.int64)
    if len(images)<2 or len(images)!=len(times) or not np.all(np.diff(stamps)>0):
        raise ValueError('Invalid Voltmeter input frame/timestamp sequence')
    chunks=[]
    for image,stamp in zip(images,stamps):
        frame=cv2.imread(str(image),cv2.IMREAD_GRAYSCALE)
        if frame is None:raise ValueError(f'Cannot decode {image}')
        ev=sim.generate_events(frame,int(stamp))
        if ev is not None:chunks.append(ev)
    a.output.mkdir(parents=True,exist_ok=True)
    events=np.concatenate(chunks) if chunks else np.empty((0,4))
    np.savez_compressed(a.output/'events.npz',t=events[:,0],x=events[:,1],y=events[:,2],p=events[:,3])
    (a.output/'completion.json').write_text(json.dumps(dict(status='complete',frames_read=len(images),
        events=len(events),parameters=parameters,seed=a.seed,device='cpu',gain_scale=a.gain_scale))+'\n')


if __name__=='__main__':main()
