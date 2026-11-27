from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import torch
from torch import Tensor


def _normalize_quat(q: Tensor) -> Tensor:
    return q / (torch.linalg.norm(q, dim=-1, keepdim=True).clamp_min(1e-12))


def quat_slerp(q0: Tensor, q1: Tensor, t: float | Tensor) -> Tensor:
    """Spherical linear interpolation for wxyz quaternions."""
    q0 = _normalize_quat(q0)
    q1 = _normalize_quat(q1)
    # ensure shortest path
    dot = (q0 * q1).sum(dim=-1, keepdim=True)
    q1 = torch.where(dot < 0, -q1, q1)
    dot = (q0 * q1).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    omega = torch.acos(dot)
    sin_omega = torch.sin(omega).clamp_min(1e-8)
    t_t = torch.as_tensor(t, dtype=q0.dtype, device=q0.device)
    # near-parallel: lerp
    a = torch.sin((1.0 - t_t) * omega) / sin_omega
    b = torch.sin(t_t * omega) / sin_omega
    out = a * q0 + b * q1
    near = (omega.abs() < 1e-6).expand_as(out)
    lerp = _normalize_quat((1.0 - t_t) * q0 + t_t * q1)
    return torch.where(near, lerp, _normalize_quat(out))


def quat_slerp_with_tangent(
    q0: Tensor, q1: Tensor, t: float | Tensor
) -> Tuple[Tensor, Tensor]:
    """Return SLERP value and exact derivative with respect to ``t``."""
    q0 = _normalize_quat(q0)
    q1 = _normalize_quat(q1)
    dot = (q0 * q1).sum(dim=-1, keepdim=True)
    q1 = torch.where(dot < 0, -q1, q1)
    dot = (q0 * q1).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    omega = torch.acos(dot)
    sin_omega = torch.sin(omega).clamp_min(1e-8)
    tt = torch.as_tensor(t, dtype=q0.dtype, device=q0.device)
    a = torch.sin((1.0 - tt) * omega) / sin_omega
    b = torch.sin(tt * omega) / sin_omega
    da = -omega * torch.cos((1.0 - tt) * omega) / sin_omega
    db = omega * torch.cos(tt * omega) / sin_omega
    value = a * q0 + b * q1
    tangent = da * q0 + db * q1

    lerp_value = (1.0 - tt) * q0 + tt * q1
    lerp_delta = q1 - q0
    lerp_norm = lerp_value.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    lerp_q = lerp_value / lerp_norm
    lerp_dq = (
        lerp_delta - lerp_q * (lerp_q * lerp_delta).sum(dim=-1, keepdim=True)
    ) / lerp_norm
    near = omega.abs() < 1e-6
    q = torch.where(near.expand_as(value), lerp_q, value)
    dq = torch.where(near.expand_as(tangent), lerp_dq, tangent)
    # Remove roundoff in the radial component so downstream rotation JVPs see
    # the tangent of a unit quaternion.
    q = _normalize_quat(q)
    dq = dq - q * (q * dq).sum(dim=-1, keepdim=True)
    return q, dq


def quat_to_rotmat(q: Tensor) -> Tensor:
    q = _normalize_quat(q)
    w, x, y, z = q.unbind(dim=-1)
    ww, xx, yy, zz = w * w, x * x, y * y, z * z
    wx, wy, wz = w * x, w * y, w * z
    xy, xz, yz = x * y, x * z, y * z
    r00 = ww + xx - yy - zz
    r01 = 2 * (xy - wz)
    r02 = 2 * (xz + wy)
    r10 = 2 * (xy + wz)
    r11 = ww - xx + yy - zz
    r12 = 2 * (yz - wx)
    r20 = 2 * (xz - wy)
    r21 = 2 * (yz + wx)
    r22 = ww - xx - yy + zz
    return torch.stack(
        [
            torch.stack([r00, r01, r02], dim=-1),
            torch.stack([r10, r11, r12], dim=-1),
            torch.stack([r20, r21, r22], dim=-1),
        ],
        dim=-2,
    )


def quat_to_rotmat_with_tangent(q: Tensor, dq: Tensor) -> Tuple[Tensor, Tensor]:
    """Return a quaternion rotation matrix and its exact directional derivative."""
    norm = q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    qn = q / norm
    dqn = (dq - qn * (qn * dq).sum(dim=-1, keepdim=True)) / norm
    w, x, y, z = qn.unbind(dim=-1)
    dw, dx, dy, dz = dqn.unbind(dim=-1)

    def dprod(a, da, b, db):
        return da * b + a * db

    dww = 2 * w * dw
    dxx = 2 * x * dx
    dyy = 2 * y * dy
    dzz = 2 * z * dz
    dwx = dprod(w, dw, x, dx)
    dwy = dprod(w, dw, y, dy)
    dwz = dprod(w, dw, z, dz)
    dxy = dprod(x, dx, y, dy)
    dxz = dprod(x, dx, z, dz)
    dyz = dprod(y, dy, z, dz)
    dR = torch.stack(
        [
            torch.stack([dww + dxx - dyy - dzz, 2 * (dxy - dwz), 2 * (dxz + dwy)], dim=-1),
            torch.stack([2 * (dxy + dwz), dww - dxx + dyy - dzz, 2 * (dyz - dwx)], dim=-1),
            torch.stack([2 * (dxz - dwy), 2 * (dyz + dwx), dww - dxx - dyy + dzz], dim=-1),
        ],
        dim=-2,
    )
    return quat_to_rotmat(qn), dR


def rotmat_to_quat(R: Tensor) -> Tensor:
    """Convert 3x3 rotation matrix to wxyz quaternion."""
    # Shepperd's method
    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    q = torch.zeros(*R.shape[:-2], 4, dtype=R.dtype, device=R.device)
    # branchless-ish via conditions
    t0 = trace
    s0 = torch.sqrt(t0 + 1.0).clamp_min(1e-12) * 2
    q0 = torch.stack(
        [
            0.25 * s0,
            (R[..., 2, 1] - R[..., 1, 2]) / s0,
            (R[..., 0, 2] - R[..., 2, 0]) / s0,
            (R[..., 1, 0] - R[..., 0, 1]) / s0,
        ],
        dim=-1,
    )
    # fallbacks for other cases — use torch.linalg for robustness via eigh of K matrix
    K = torch.zeros(*R.shape[:-2], 4, 4, dtype=R.dtype, device=R.device)
    K[..., 0, 0] = R[..., 0, 0] - R[..., 1, 1] - R[..., 2, 2]
    K[..., 1, 1] = R[..., 1, 1] - R[..., 0, 0] - R[..., 2, 2]
    K[..., 2, 2] = R[..., 2, 2] - R[..., 0, 0] - R[..., 1, 1]
    K[..., 3, 3] = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    K[..., 0, 1] = K[..., 1, 0] = R[..., 0, 1] + R[..., 1, 0]
    K[..., 0, 2] = K[..., 2, 0] = R[..., 0, 2] + R[..., 2, 0]
    K[..., 0, 3] = K[..., 3, 0] = R[..., 2, 1] - R[..., 1, 2]
    K[..., 1, 2] = K[..., 2, 1] = R[..., 1, 2] + R[..., 2, 1]
    K[..., 1, 3] = K[..., 3, 1] = R[..., 0, 2] - R[..., 2, 0]
    K[..., 2, 3] = K[..., 3, 2] = R[..., 1, 0] - R[..., 0, 1]
    K = K / 3.0
    eigvals, eigvecs = torch.linalg.eigh(K)
    q = eigvecs[..., :, -1]
    # eigh returns xyzw-like ordering in standard Markley: actually eigenvector is [x,y,z,w]
    q = torch.stack([q[..., 3], q[..., 0], q[..., 1], q[..., 2]], dim=-1)
    return _normalize_quat(q)


def se3_from_Rt(R: Tensor, t: Tensor) -> Tensor:
    T = torch.eye(4, dtype=R.dtype, device=R.device).expand(*R.shape[:-2], 4, 4).clone()
    T[..., :3, :3] = R
    T[..., :3, 3] = t
    return T


def invert_se3(T: Tensor) -> Tensor:
    R = T[..., :3, :3]
    t = T[..., :3, 3]
    Rt = R.transpose(-1, -2)
    out = torch.eye(4, dtype=T.dtype, device=T.device).expand_as(T).clone()
    out[..., :3, :3] = Rt
    out[..., :3, 3] = -(Rt @ t.unsqueeze(-1)).squeeze(-1)
    return out


@dataclass
class SE3Trajectory:
    """Piecewise SE3 with linear translation + SLERP rotation.

    Knots must be strictly increasing. Outside range raises.
    At interior knots, right derivative is used; at last knot, left derivative.
    """

    times: Tensor  # [K]
    translations: Tensor  # [K, 3]
    quaternions: Tensor  # [K, 4] wxyz

    def __post_init__(self) -> None:
        self.times = self.times.to(dtype=torch.float64)
        # Interpolate poses before the single conversion at the renderer
        # boundary. Float32 interpolation of large world coordinates and
        # nearly parallel quaternions can move backwards between adjacent
        # microseconds, repeatedly toggling a rasterizer's alpha cutoff.
        self.translations = self.translations.to(dtype=torch.float64)
        self.quaternions = _normalize_quat(self.quaternions.to(dtype=torch.float64))
        if self.times.ndim != 1 or self.times.numel() < 2:
            raise ValueError("SE3Trajectory requires >= 2 knots")
        if not torch.all(self.times[1:] > self.times[:-1]):
            raise ValueError("trajectory times must be strictly increasing")

    def _segment(self, t: float) -> Tuple[int, float]:
        times = self.times
        if t < float(times[0]) - 1e-12 or t > float(times[-1]) + 1e-12:
            raise ValueError(f"time {t} outside trajectory [{float(times[0])}, {float(times[-1])}]")
        # right-closed interior: find rightmost i with times[i] <= t
        idx = int(torch.searchsorted(times, torch.tensor(t, dtype=times.dtype), right=True)) - 1
        idx = max(0, min(idx, times.numel() - 2))
        t0 = float(times[idx])
        t1 = float(times[idx + 1])
        alpha = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
        # at exact last knot, use last segment (left derivative)
        if abs(t - float(times[-1])) < 1e-12:
            idx = times.numel() - 2
            t0 = float(times[idx])
            t1 = float(times[idx + 1])
            alpha = 1.0
        return idx, alpha

    def sample(self, t: float) -> Tensor:
        i, a = self._segment(t)
        p = self.translations[i] + a * (self.translations[i + 1] - self.translations[i])
        q = quat_slerp(self.quaternions[i], self.quaternions[i + 1], a)
        return se3_from_Rt(quat_to_rotmat(q), p)

    def sample_with_tangent(self, t: float) -> Tuple[Tensor, Tensor]:
        """Return (T, dT/dt) with analytical segment derivatives."""
        if (os.environ.get('EVENTGS_CPU_POSE_BACKEND')=='numpy' and
                all(v.device.type=='cpu' and not v.requires_grad for v in
                    (self.times,self.translations,self.quaternions))):
            from evroot.adapters.cpu_pose import sample_pose_numpy
            return sample_pose_numpy(self.times,self.translations,self.quaternions,float(t))
        i, a = self._segment(t)
        t0 = float(self.times[i])
        t1 = float(self.times[i + 1])
        dt = max(t1 - t0, 1e-12)
        p0, p1 = self.translations[i], self.translations[i + 1]
        q0, q1 = self.quaternions[i], self.quaternions[i + 1]
        p = p0 + a * (p1 - p0)
        dp_dt = (p1 - p0) / dt
        q_val, dq_da = quat_slerp_with_tangent(q0, q1, a)
        dq_dt = dq_da / dt
        R, dR_dt = quat_to_rotmat_with_tangent(q_val, dq_dt)
        T = se3_from_Rt(R, p)
        dT = torch.zeros_like(T)
        dT[:3, :3] = dR_dt
        dT[:3, 3] = dp_dt
        return T, dT


@dataclass
class CameraTrajectory:
    """Camera trajectory over time.

    ``pose_space='w2c'`` stores world-to-camera knots (legacy).
    ``pose_space='c2w'`` stores camera-center translation and c2w rotation,
    then inverts. Linear interpolation of w2c translation is not a straight
    camera-center path.
    """

    se3_w2c: SE3Trajectory
    intrinsics: Tensor  # [3,3]
    width: int
    height: int
    pose_space: str = "w2c"
    projection_window: Optional[tuple[int,int,int,int]] = None

    def crop(self,x:int,y:int,width:int,height:int):
        from dataclasses import replace
        if min(x,y)<0 or min(width,height)<=0 or x+width>self.width or y+height>self.height:
            raise ValueError('Camera crop outside native pixels')
        native_w,native_h,origin_x,origin_y=self.projection_window or (self.width,self.height,0,0)
        K=self.intrinsics.clone();K[0,2]-=x;K[1,2]-=y
        return replace(self,intrinsics=K,width=width,height=height,
            projection_window=(native_w,native_h,origin_x+x,origin_y+y))

    def sample_with_tangent(self, t: float):
        from evroot.renderer.render_types import CameraState, CameraTangent

        T, dT = self.se3_w2c.sample_with_tangent(t)
        if self.pose_space == "c2w":
            if os.environ.get('EVENTGS_CPU_POSE_BACKEND')=='numpy' and T.device.type=='cpu' and not T.requires_grad:
                from evroot.adapters.cpu_pose import invert_pose_numpy
                w2c,dw2c=invert_pose_numpy(T,dT)
            else:
                w2c = invert_se3(T)
                dw2c = -(w2c @ dT @ w2c)
        elif self.pose_space == "w2c":
            w2c, dw2c = T, dT
        else:
            raise ValueError(f"unknown pose_space={self.pose_space!r}")
        cam = CameraState(
            timestamp=t,
            width=self.width,
            height=self.height,
            intrinsics=self.intrinsics.clone(),
            world_to_camera=w2c,
            projection_window=self.projection_window,
        )
        tang = CameraTangent(d_world_to_camera_dt=dw2c)
        return cam, tang


def look_at_w2c(
    eye: Tensor,
    target: Tensor,
    up: Optional[Tensor] = None,
) -> Tensor:
    """OpenCV-style world-to-camera: +X right, +Y down, +Z forward."""
    eye = eye.reshape(3).to(dtype=torch.float32)
    target = target.reshape(3).to(dtype=torch.float32)
    if up is None:
        up = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32, device=eye.device)
    else:
        up = up.reshape(3).to(dtype=torch.float32, device=eye.device)
    z = target - eye
    z = z / z.norm().clamp_min(1e-8)
    x = torch.linalg.cross(z, up)
    if float(x.norm()) < 1e-6:
        alt = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32, device=eye.device)
        x = torch.linalg.cross(z, alt)
    x = x / x.norm().clamp_min(1e-8)
    y = torch.linalg.cross(z, x)
    y = y / y.norm().clamp_min(1e-8)
    R_c2w = torch.stack([x, y, z], dim=1)
    R_w2c = R_c2w.transpose(0, 1)
    t = -(R_w2c @ eye)
    return se3_from_Rt(R_w2c, t)


def constant_velocity_from_pose(
    w2c0: Tensor,
    t0: float,
    t1: float,
    linear_velocity_world: Optional[Tensor] = None,
    angular_velocity_camera: Optional[Tensor] = None,
) -> SE3Trajectory:
    """Build a 2-knot trajectory. Default: static pose (zero velocity)."""
    R0 = w2c0[:3, :3]
    p0 = w2c0[:3, 3]
    q0 = rotmat_to_quat(R0)
    if linear_velocity_world is None:
        linear_velocity_world = torch.zeros(3, dtype=torch.float32)
    # interpret as world-frame translation of camera center velocity → affects w2c translation
    # For demo: apply velocity in w2c translation space directly if provided as w2c-space.
    p1 = p0 + linear_velocity_world.to(p0) * (t1 - t0)
    q1 = q0
    if angular_velocity_camera is not None and float(torch.linalg.norm(angular_velocity_camera)) > 0:
        # small rotation about camera axes over duration
        omega = angular_velocity_camera.to(p0) * (t1 - t0)
        angle = float(torch.linalg.norm(omega))
        axis = omega / max(angle, 1e-12)
        half = angle * 0.5
        dq = torch.tensor(
            [math.cos(half), *(math.sin(half) * axis).tolist()],
            dtype=torch.float32,
            device=q0.device,
        )
        # q1 = dq ⊗ q0
        w1, x1, y1, z1 = dq
        w2, x2, y2, z2 = q0
        q1 = torch.stack(
            [
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            ]
        )
        q1 = _normalize_quat(q1)
    times = torch.tensor([t0, t1], dtype=torch.float64)
    return SE3Trajectory(times, torch.stack([p0, p1]), torch.stack([q0, q1]))
