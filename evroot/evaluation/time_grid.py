"""Dense sampling grids with one exact end point and no rounded duplicates."""
import math
import numpy as np


def regular_time_grid(start: float, end: float, step: float) -> np.ndarray:
    if not all(math.isfinite(value) for value in (start,end,step)) or end<=start or step<=0:
        raise ValueError('Finite increasing interval and positive sampling step required')
    tolerance=max(16*np.spacing(max(abs(start),abs(end),1.)),step*1e-9)
    intervals=max(1,int(math.ceil(((end-start)-tolerance)/step)))
    times=np.r_[start+np.arange(intervals,dtype=np.float64)*step,float(end)]
    if not bool((np.diff(times)>0).all()):
        raise ValueError('Sampling step collapses at the timestamp precision')
    return times


def shifted_time_grid(start: float,end: float,step: float,phase_fraction: float) -> np.ndarray:
    """Shift interior samples while retaining the same sensor start/end state."""
    regular=regular_time_grid(start,end,step)
    if not math.isfinite(phase_fraction) or not 0<=phase_fraction<1:
        raise ValueError('Sampling phase must be in [0,1)')
    if phase_fraction==0:return regular
    tolerance=max(16*np.spacing(max(abs(start),abs(end),1.)),step*1e-9)
    interior=start+(np.arange(len(regular),dtype=np.float64)+phase_fraction)*step
    interior=interior[(interior>start+tolerance)&(interior<end-tolerance)]
    result=np.r_[start,interior,end]
    if not bool((np.diff(result)>0).all()):raise ValueError('Shifted samples collapse at timestamp precision')
    return result
