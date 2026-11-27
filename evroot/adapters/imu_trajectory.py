"""Endpoint constrained gyro densification of an existing camera trajectory.

No RGB or event measurements enter this operation. Gyroscope observations are
expressed in the camera body frame; the coarse pose endpoints fix gauge and
remove per-segment integrated drift. Translation keeps the original camera
trajectory, with the optional rigid IMU lever-arm correction.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def densify_translation_with_acceleration(coarse_times,coarse_c2w,dense_times,dense_c2w,
        imu_times,acceleration_imu,camera_from_imu):
    """Position-endpoint constrained IMU translation, without event/image fitting.

    Estimate one constant world acceleration offset (gravity + constant sensor
    bias) by coarse-knot velocity continuity. Integrate measured specific force
    inside each interval, solving its initial velocity from the two positions.
    Camera/IMU lever arms are applied at the IMU origin, not added twice.
    This is a diagnostic, not a replacement for a full visual-inertial smoother.
    """
    coarse_times=np.asarray(coarse_times,dtype=np.float64);dense_times=np.asarray(dense_times,dtype=np.float64)
    coarse=np.asarray(coarse_c2w,dtype=np.float64);dense=np.asarray(dense_c2w,dtype=np.float64)
    stamps=np.asarray(imu_times,dtype=np.float64);force=np.asarray(acceleration_imu,dtype=np.float64)
    extrinsic=np.asarray(camera_from_imu,dtype=np.float64)
    if (len(coarse_times)<4 or coarse.shape!=(len(coarse_times),4,4) or dense.shape!=(len(dense_times),4,4)
            or stamps.ndim!=1 or force.shape!=(len(stamps),3) or extrinsic.shape!=(4,4)
            or any(not np.isfinite(a).all() for a in (coarse_times,coarse,dense_times,dense,stamps,force,extrinsic))
            or any(np.any(np.diff(a)<=0) for a in (coarse_times,dense_times,stamps))
            or dense_times[0]!=coarse_times[0] or dense_times[-1]!=coarse_times[-1]
            or stamps[0]>dense_times[0] or stamps[-1]<dense_times[-1]):
        raise ValueError('Invalid acceleration trajectory observations')
    ids=np.searchsorted(dense_times,coarse_times).clip(0,len(dense_times)-1)
    before=(ids-1).clip(0)
    ids=np.where(np.abs(dense_times[before]-coarse_times)<np.abs(dense_times[ids]-coarse_times),before,ids)
    if not np.allclose(dense_times[ids],coarse_times,atol=1e-10,rtol=0):
        raise ValueError('Dense trajectory must retain every coarse knot')
    if not np.allclose(dense[ids],coarse,atol=1e-9,rtol=0):raise ValueError('Coarse pose endpoints changed')
    rotation=extrinsic[:3,:3];lever=extrinsic[:3,3]
    if not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-5) or np.linalg.det(rotation)<.999:
        raise ValueError('IMU-to-camera extrinsic must be a rotation')
    interpolated=np.stack([np.interp(dense_times,stamps,force[:,k]) for k in range(3)],axis=-1)
    world_force=(dense[:,:3,:3]@rotation@interpolated[...,None])[...,0]
    centers=coarse[:,:3,3]+(coarse[:,:3,:3]@lever[...,None])[...,0]
    segments=[];initial_velocities=[];terminal_velocities=[];durations=np.diff(coarse_times)
    for i,(lo,hi) in enumerate(zip(ids[:-1],ids[1:])):
        times=dense_times[lo:hi+1]-coarse_times[i];dt=np.diff(times);a=world_force[lo:hi+1]
        velocity=np.r_[np.zeros((1,3)),np.cumsum(.5*(a[:-1]+a[1:])*dt[:,None],axis=0)]
        position=np.r_[np.zeros((1,3)),np.cumsum(velocity[:-1]*dt[:,None]+
            (a[:-1]/3+a[1:]/6)*dt[:,None]**2,axis=0)]
        initial=(centers[i+1]-centers[i]-position[-1])/durations[i]
        initial_velocities.append(initial);terminal_velocities.append(initial+velocity[-1])
        segments.append((lo,hi,times,position,initial))
    jump=np.asarray(initial_velocities)[1:]-np.asarray(terminal_velocities)[:-1]
    offset=np.median(jump/(.5*(durations[:-1]+durations[1:]))[:,None],axis=0)
    result=dense.copy()
    for i,(lo,hi,times,position,initial) in enumerate(segments):
        velocity=initial-.5*offset*durations[i]
        imu_center=centers[i]+velocity*times[:,None]+position+.5*offset*times[:,None]**2
        result[lo:hi+1,:3,3]=imu_center-(dense[lo:hi+1,:3,:3]@lever[...,None])[...,0]
    result[ids]=coarse
    displacement=np.linalg.norm(result[:,:3,3]-dense[:,:3,3],axis=-1)
    return result,dict(policy='endpoint_acceleration_world_offset_velocity_continuity_v1',
        world_acceleration_offset=offset.tolist(),offset_norm_mps2=float(np.linalg.norm(offset)),
        translation_residual_m_max=float(displacement.max()),translation_residual_m_p95=float(np.percentile(displacement,95)),
        closure_velocity_jump_mps_median=float(np.median(np.linalg.norm(jump,axis=-1))),
        corrected_velocity_jump_mps_median=float(np.median(np.linalg.norm(
            jump-offset*.5*(durations[:-1]+durations[1:])[:,None],axis=-1))),
        images_used=False,events_used=False)


def scale_gyro_residual(dense_c2w,coarse_c2w,gain,*,camera_from_imu_translation=None):
    """Diagnostic gain on measured within-segment rotation, not pose drift.

    Coarse pose orientations remain exact wherever the gyro residual is zero.
    The world IMU origin remains fixed under the optional lever-arm correction.
    No event/image observation is used here. This is NOT enabled by default.
    """
    dense=np.asarray(dense_c2w,dtype=np.float64);coarse=np.asarray(coarse_c2w,dtype=np.float64)
    gains=np.broadcast_to(np.asarray(gain,dtype=np.float64),(3,))
    if (dense.shape!=coarse.shape or dense.ndim!=3 or dense.shape[1:]!=(4,4)
            or not np.isfinite(dense).all() or not np.isfinite(coarse).all()
            or not np.isfinite(gains).all() or np.any(gains<0)):
        raise ValueError('Invalid gyro residual diagnostic')
    if np.all(gains==1):return dense.copy()
    vector=Rotation.from_matrix(coarse[:,:3,:3].transpose(0,2,1)@dense[:,:3,:3]).as_rotvec()
    result=dense.copy();result[:,:3,:3]=coarse[:,:3,:3]@Rotation.from_rotvec(vector*gains).as_matrix()
    if camera_from_imu_translation is not None:
        lever=np.asarray(camera_from_imu_translation,dtype=np.float64)
        if lever.shape!=(3,) or not np.isfinite(lever).all():raise ValueError('Invalid IMU lever arm')
        result[:,:3,3]+=((dense[:,:3,:3]-result[:,:3,:3])@lever[...,None])[...,0]
    return result


def densify_with_gyro(pose_times, c2w, imu_times, omega_imu, camera_from_imu):
    times = np.asarray(pose_times, dtype=np.float64)
    poses = np.asarray(c2w, dtype=np.float64)
    stamps = np.asarray(imu_times, dtype=np.float64)
    omega = np.asarray(omega_imu, dtype=np.float64)
    extrinsic = np.asarray(camera_from_imu, dtype=np.float64)
    if (times.ndim != 1 or len(times) < 2 or poses.shape != (len(times), 4, 4)
            or stamps.ndim != 1 or len(stamps) < 2 or omega.shape != (len(stamps), 3)
            or extrinsic.shape != (4, 4)):
        raise ValueError('Invalid pose/IMU shapes')
    if not all(np.isfinite(a).all() for a in (times, poses, stamps, omega, extrinsic)):
        raise ValueError('Nonfinite pose/IMU observations')
    if np.any(np.diff(times) <= 0) or np.any(np.diff(stamps) <= 0):
        raise ValueError('Pose and IMU timestamps must strictly increase')
    if stamps[0] > times[0] or stamps[-1] < times[-1]:
        raise ValueError('IMU observations must bracket every retained pose segment')
    rotation = extrinsic[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or np.linalg.det(rotation) < .999:
        raise ValueError('IMU-to-camera extrinsic must be a rotation')
    omega_camera = omega @ rotation.T
    lever = extrinsic[:3, 3]
    out_times, out_poses, errors, drift_rates = [], [], [], []
    for i in range(len(times)-1):
        t0, t1 = times[i:i+2]
        knots = np.r_[t0, stamps[(stamps > t0) & (stamps < t1)], t1]
        dt = np.diff(knots)
        mid = (knots[1:]+knots[:-1])*.5
        rates = np.stack([np.interp(mid, stamps, omega_camera[:, k]) for k in range(3)], axis=1)
        integrated = [Rotation.identity()]
        for rate, step in zip(rates, dt):
            integrated.append(integrated[-1]*Rotation.from_rotvec(rate*step))
        endpoints = Rotation.from_matrix(poses[i:i+2, :3, :3])
        target = endpoints[0].inv()*endpoints[1]
        closure = (integrated[-1].inv()*target).as_rotvec()
        drift_rates.append(float(np.linalg.norm(closure)/(t1-t0)))
        baseline = Slerp([t0, t1], endpoints)(knots)
        for j, stamp in enumerate(knots[:-1]):
            fraction = (stamp-t0)/(t1-t0)
            corrected = endpoints[0]*integrated[j]*Rotation.from_rotvec(fraction*closure)
            pose = np.eye(4)
            pose[:3, :3] = corrected.as_matrix()
            pose[:3, 3] = (1-fraction)*poses[i, :3, 3]+fraction*poses[i+1, :3, 3]
            # Keep the interpolated world IMU origin fixed while rotating the
            # event camera about it, rather than silently translating the rig.
            pose[:3, 3] += (baseline[j].as_matrix()-pose[:3, :3]) @ lever
            if j == 0:
                pose = poses[i].copy()  # exact coarse endpoint, not a reprojection
            out_times.append(stamp)
            out_poses.append(pose)
            errors.append(float(np.linalg.norm((baseline[j].inv()*corrected).as_rotvec())))
    out_times.append(times[-1])
    out_poses.append(poses[-1].copy())
    return np.asarray(out_times), np.asarray(out_poses), dict(
        policy='gyro_body_integration_endpoint_rotation_closure_v1',
        source_pose_knots=len(times), output_pose_knots=len(out_times),
        source_pose_dt_median=float(np.median(np.diff(times))),
        imu_dt_median=float(np.median(np.diff(stamps))),
        residual_rotation_rad_p95=float(np.percentile(errors, 95)),
        residual_rotation_rad_max=float(max(errors)),
        endpoint_drift_rate_rad_s_median=float(np.median(drift_rates)),
        camera_from_imu=extrinsic.tolist(), images_used=False, events_used=False)
