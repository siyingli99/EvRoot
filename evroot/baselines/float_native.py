"""Validate lossless RGB-baseline inputs and optional shared sensor memory."""
from pathlib import Path
import json
import numpy as np


def load_float_input(path,cp,cn):
    path=Path(path)
    if path.suffix=='.json':
        description=json.loads(path.read_text())
        def array(key,dtype):
            relative=description.get(key)
            if relative is None:return None
            target=(path.parent/relative).resolve()
            from evroot.evaluation.provenance import file_sha256
            if file_sha256(target)!=description['sha256'][key]:raise ValueError(f'Changed float input {key}')
            return np.asarray(np.load(target,mmap_mode='r',allow_pickle=False),dtype=dtype)
        logs=array('log_luminance',np.float32);times=array('times',np.float64);residual=array('initial_residual',np.float64)
    else:
        with np.load(path,allow_pickle=False) as data:
            logs=np.asarray(data['log_luminance'],dtype=np.float32)
            times=np.asarray(data['times'],dtype=np.float64)
            residual=np.asarray(data['initial_residual'],dtype=np.float64) if 'initial_residual' in data.files else None
    if (logs.ndim!=3 or len(logs)<2 or times.shape!=(len(logs),) or
            not all(np.isfinite(logs[i:i+16]).all() for i in range(0,len(logs),16))
            or not np.isfinite(times).all() or not np.all(np.diff(times)>0)):
        raise ValueError('Need finite TxHxW floating log frames and increasing times')
    if not np.isfinite(cp+cn) or min(cp,cn)<=0:raise ValueError('Positive finite thresholds required')
    if residual is not None and (residual.shape!=logs.shape[1:] or not np.isfinite(residual).all()
            or np.any(residual<=-cn) or np.any(residual>=cp)):
        raise ValueError('Initial residual must lie strictly inside the sensor thresholds')
    return logs,times,residual


def render_float_cache(scene,directory,*,start,end,fps,epsilon,near,signature):
    """Write a bounded-memory RGB baseline cache; never used by direct inference."""
    import time
    import torch
    from evroot.renderer.gsplat_primal_backend import GsplatPrimalBackend
    from evroot.renderer.scene_primal_session import ScenePrimalRenderSession
    from evroot.evaluation.dense_frame_oracle import rgb_to_log_luminance
    from evroot.evaluation.provenance import file_sha256
    from evroot.evaluation.time_grid import regular_time_grid
    directory=Path(directory);manifest=directory/'manifest.json'
    settings=dict(start=start,end=end,fps=fps,epsilon=epsilon,near=near,source_signature=signature)
    if manifest.is_file():
        metadata=json.loads(manifest.read_text())
        if metadata['settings']!=settings:raise ValueError('Float cache settings changed; choose a new protocol output')
        for key in ('log_luminance','times'):
            if file_sha256(directory/metadata[key])!=metadata['sha256'][key]:raise ValueError('Float frame cache content changed')
        return metadata
    directory.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
    times=regular_time_grid(start,end,1/fps);session=ScenePrimalRenderSession(scene,GsplatPrimalBackend(near_plane=near,require_cuda=True))
    output=None
    for index,t in enumerate(times):
        value=rgb_to_log_luminance(session(float(t)).rgb,eps=epsilon).detach().cpu().numpy().astype(np.float32,copy=False)
        if output is None:output=np.lib.format.open_memmap(directory/'log_luminance.npy',mode='w+',dtype=np.float32,shape=(len(times),*value.shape))
        output[index]=value
    output.flush();del output
    np.save(directory/'times.npy',times)
    metadata=dict(settings=settings,frames=len(times),log_luminance='log_luminance.npy',times='times.npy',
        generation_render_wall_s=time.perf_counter()-started,input_encoding='float32 RGB log luminance; no PNG quantization',
        sha256={key:file_sha256(directory/f'{key}.npy') for key in ('log_luminance','times')})
    manifest.write_text(json.dumps(metadata,indent=2)+'\n');return metadata


def run_float_native_baseline(method,cache,destination,*,root,cp,cn,epsilon,phase_seed=None,phase_origin=(0,0),python=None):
    """Call native APIs in their isolated runtimes and verify their completion."""
    import os,subprocess,sys,time
    import torch
    from evroot.evaluation.provenance import file_sha256
    from evroot.sensor.event_state import EventBatch
    from evroot.sensor.initial_phase import phase_reference
    root=Path(root);cache=Path(cache);destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    metadata=json.loads((cache/'manifest.json').read_text());description={}
    description['sha256']={}
    for key in ('log_luminance','times'):
        description[key]=os.path.relpath(cache/metadata[key],destination)
        description['sha256'][key]=metadata['sha256'][key]
    if phase_seed is not None:
        shape=np.load(cache/metadata['log_luminance'],mmap_mode='r').shape[1:]
        zero=torch.zeros(shape,dtype=torch.float64)
        residual=-phase_reference(zero,cp,cn,seed=phase_seed,origin=phase_origin)
        np.save(destination/'initial_residual.npy',residual.numpy())
        description['initial_residual']='initial_residual.npy'
        description['sha256']['initial_residual']=file_sha256(destination/'initial_residual.npy')
    input_file=destination/'input.json';input_file.write_text(json.dumps(description,indent=2)+'\n')
    python=python or (root/'third_party/envs/esim/bin/python' if method=='esim' else Path(sys.executable))
    native=destination/'native'
    command=[str(python),str(root/'experiments/scripts/run_float_native.py'),'--method',method,'--input',str(input_file.resolve()),
        '--output',str(native.resolve()),'--cp',str(cp),'--cn',str(cn),'--epsilon',str(epsilon)]
    begin=time.perf_counter()
    with (destination/'native.log').open('w') as log:subprocess.check_call(command,cwd=root,stdout=log,stderr=subprocess.STDOUT)
    elapsed=time.perf_counter()-begin;completion=json.loads((native/'completion.json').read_text())
    if (completion['status']!='complete' or completion['frames_read']!=metadata['frames']
            or completion['input_encoding']!='float' or completion.get('input_sha256')!=file_sha256(input_file)):
        raise RuntimeError('Missing or mismatched native float execution attestation')
    with np.load(native/'events.npz',allow_pickle=False) as data:
        events=EventBatch(**{key:torch.from_numpy(data[key].copy()) for key in ('x','y','t','p')})
    return events,{**completion,'process_wall_s':elapsed,'rgb_input':metadata}
