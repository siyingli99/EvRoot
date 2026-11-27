#!/usr/bin/env python3
"""Use published ESIM/v2e APIs with floating frames and explicit sensor memory.

Only API input/state initialization differs from the PNG command-line adapters.
The event generators and their published numerical precision remain unchanged.
"""
from __future__ import annotations
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from evroot.baselines.float_native import load_float_input


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method',choices=('esim','v2e'),required=True)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cp',type=float,required=True);p.add_argument('--cn',type=float,required=True)
    p.add_argument('--epsilon',type=float,default=1e-6)
    p.add_argument('--encoding',choices=('float','uint8'),default='float')
    p.add_argument('--hdr',action='store_true',help='v2e published HDR/log-input option, separately labelled')
    args=p.parse_args();torch.set_num_threads(2)
    if (args.output/'completion.json').exists():raise FileExistsError('Choose a new native run output')
    setup=time.perf_counter();logs,times,residual=load_float_input(args.input,args.cp,args.cn)
    if args.epsilon<=0:raise ValueError('Positive log epsilon required')
    def gray_frame(index):
        gray=np.maximum(np.exp(logs[index].astype(np.float64))-args.epsilon,0.)
        return np.clip(np.rint(gray*255),0,255)/255 if args.encoding=='uint8' else gray
    def log_frame(index):
        return np.log(gray_frame(index)+args.epsilon).astype(np.float32) if args.encoding=='uint8' else logs[index].copy()
    H,W=logs.shape[1:];chunks=[]
    if args.method=='esim':
        import esim_torch
        model=esim_torch.ESIM(args.cn,args.cp,0)
        stamps=np.rint((times-times[0])*1e9).astype(np.int64)
        if not np.all(np.diff(stamps)>0):raise ValueError('Timestamps collapse at native nanosecond precision')
        model.forward(torch.from_numpy(log_frame(0)).cuda(),torch.tensor(int(stamps[0]),dtype=torch.int64,device='cuda'))
        if residual is not None:
            # This field is exposed by the official Python API. Keep the true
            # previous image/time; update only the threshold reference state.
            model.initial_reference_values=model.initial_reference_values-torch.from_numpy(residual).to(model.initial_reference_values)
        def advance(index):
            result=model.forward(torch.from_numpy(log_frame(index)).cuda(),torch.tensor(int(stamps[index]),dtype=torch.int64,device='cuda'))
            if result is None:return None
            return np.column_stack((result['t'].cpu().numpy()*1e-9+times[0],
                result['x'].cpu().numpy(),result['y'].cpu().numpy(),result['p'].cpu().numpy()))
        api='esim_torch.ESIM.forward; initial_reference_values initialization only'
        implementation_files=[str(Path(module.__file__).resolve()) for name,module in sys.modules.items()
            if name.startswith('esim') and getattr(module,'__file__',None) and Path(module.__file__).suffix in {'.py','.so'}]
    else:
        sys.path.insert(0,str(ROOT/'third_party/v2e'))
        from v2ecore.emulator import EventEmulator
        model=EventEmulator(pos_thres=args.cp,neg_thres=args.cn,sigma_thres=0.,cutoff_hz=0.,
            leak_rate_hz=0.,refractory_period_s=0.,shot_noise_rate_hz=0.,seed=42,device='cuda',
            output_width=W,output_height=H,hdr=args.hdr)
        def image(index):return (log_frame(index)+np.log(255.)).astype(np.float32) if args.hdr else (gray_frame(index)*255).astype(np.float32)
        model.generate_events(image(0),0.)
        if residual is not None:model.base_log_frame=model.base_log_frame-torch.from_numpy(residual).to(model.base_log_frame)
        def advance(index):
            result=model.generate_events(image(index),float(times[index]-times[0]))
            # v2e returns float32 relative timestamps; add the absolute origin in float64
            if result is not None:result=result.astype(np.float64);result[:,0]+=times[0]
            return result
        api='v2ecore.emulator.EventEmulator.generate_events; base_log_frame initialization only'
        import v2ecore.emulator as implementation
        implementation_files=[str(Path(implementation.__file__).resolve())]
    torch.cuda.synchronize();setup_s=time.perf_counter()-setup;begin=time.perf_counter()
    for index in range(1,len(logs)):
        result=advance(index)
        if result is not None and len(result):chunks.append(result)
    torch.cuda.synchronize();compute_s=time.perf_counter()-begin
    events=np.concatenate(chunks) if chunks else np.empty((0,4),dtype=np.float64)
    if len(events):events=events[np.argsort(events[:,0],kind='stable')]
    args.output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output/'events.npz',t=events[:,0].astype(np.float64),
        x=events[:,1].astype(np.int32),y=events[:,2].astype(np.int32),p=np.where(events[:,3]>0,1,-1).astype(np.int8))
    report=dict(status='complete',method=args.method,api=api,frames_read=len(logs),events=len(events),
        input_encoding=args.encoding,hdr=args.hdr,log_epsilon=args.epsilon,
        initialization='shared relative threshold memory' if residual is not None else 'zero residual',
        setup_wall_s=setup_s,event_conversion_wall_s=compute_s,input=str(args.input),
        torch=torch.__version__,cuda=torch.version.cuda,seed=42,ideal_no_noise=True)
    from evroot.evaluation.provenance import file_sha256
    report['input_sha256']=file_sha256(args.input)
    report['implementation_files']={path:file_sha256(Path(path)) for path in implementation_files}
    (args.output/'completion.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
