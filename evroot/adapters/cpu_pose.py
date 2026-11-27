"""FP64 CPU interpolation without launching many tiny Torch operations.

This preserves the linear-translation/SLERP model and analytic derivative.
It is an optional execution backend, never a motion approximation.
"""
from __future__ import annotations
import math
import numpy as np
import torch


def sample_pose_numpy(times,translations,quaternions,t):
    stamps=times.detach().numpy();positions=translations.detach().numpy();quats=quaternions.detach().numpy()
    if not math.isfinite(t) or t<stamps[0]-1e-12 or t>stamps[-1]+1e-12:
        raise ValueError('Time outside CPU trajectory')
    i=max(0,min(int(np.searchsorted(stamps,t,side='right'))-1,len(stamps)-2))
    a=(t-stamps[i])/(stamps[i+1]-stamps[i])
    if abs(t-stamps[-1])<1e-12:i=len(stamps)-2;a=1.
    dt=max(stamps[i+1]-stamps[i],1e-12)
    q0=quats[i]/max(float(np.linalg.norm(quats[i])),1e-12)
    q1=quats[i+1]/max(float(np.linalg.norm(quats[i+1])),1e-12)
    if float(q0@q1)<0:q1=-q1
    omega=math.acos(max(-1.,min(1.,float(q0@q1))))
    if abs(omega)<1e-6:
        value=(1-a)*q0+a*q1;delta=q1-q0
        norm=max(float(np.linalg.norm(value)),1e-12);q=value/norm
        dq=(delta-q*float(q@delta))/norm
    else:
        s=max(math.sin(omega),1e-8)
        value=(math.sin((1-a)*omega)*q0+math.sin(a*omega)*q1)/s
        delta=(-omega*math.cos((1-a)*omega)*q0+omega*math.cos(a*omega)*q1)/s
        q=value/max(float(np.linalg.norm(value)),1e-12);dq=delta
    q=q/max(float(np.linalg.norm(q)),1e-12)
    dq=(dq-q*float(q@dq))/dt
    # Match the second normalization in quat_to_rotmat_with_tangent.
    norm=max(float(np.linalg.norm(q)),1e-12);q=q/norm;dq=(dq-q*float(q@dq))/norm
    w,x,y,z=q;dw,dx,dy,dz=dq
    R=np.array([[w*w+x*x-y*y-z*z,2*(x*y-w*z),2*(x*z+w*y)],
                [2*(x*y+w*z),w*w-x*x+y*y-z*z,2*(y*z-w*x)],
                [2*(x*z-w*y),2*(y*z+w*x),w*w-x*x-y*y+z*z]])
    dR=2*np.array([[w*dw+x*dx-y*dy-z*dz,dx*y+x*dy-dw*z-w*dz,dx*z+x*dz+dw*y+w*dy],
                  [dx*y+x*dy+dw*z+w*dz,w*dw-x*dx+y*dy-z*dz,dy*z+y*dz-dw*x-w*dx],
                  [dx*z+x*dz-dw*y-w*dy,dy*z+y*dz+dw*x+w*dx,w*dw-x*dx-y*dy+z*dz]])
    T=np.eye(4);D=np.zeros((4,4));T[:3,:3]=R;D[:3,:3]=dR
    T[:3,3]=positions[i]+a*(positions[i+1]-positions[i]);D[:3,3]=(positions[i+1]-positions[i])/dt
    return torch.from_numpy(T),torch.from_numpy(D)


def invert_pose_numpy(T,D):
    matrix=T.detach().numpy();derivative=D.detach().numpy();inverse=np.eye(4)
    inverse[:3,:3]=matrix[:3,:3].T;inverse[:3,3]=-inverse[:3,:3]@matrix[:3,3]
    return torch.from_numpy(inverse),torch.from_numpy(-(inverse@derivative@inverse))
