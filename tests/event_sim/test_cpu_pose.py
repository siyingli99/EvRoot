import pytest
import torch
from evroot.adapters.camera_trajectory import SE3Trajectory,CameraTrajectory


@pytest.mark.parametrize('angle',[0.,1e-7,.5,2.9])
def test_cpu_pose_backend_preserves_values_analytic_derivatives_and_knot_convention(monkeypatch,angle):
    times=torch.tensor([0.,.1,.23],dtype=torch.float64)
    axis=torch.tensor([.2,.8,-.4],dtype=torch.float64);axis/=axis.norm()
    phases=times*angle/.23
    quats=torch.cat((torch.cos(phases[:,None]/2),torch.sin(phases[:,None]/2)*axis),dim=-1)
    quats[1]=-quats[1]  # equivalent antipodal representation
    positions=torch.tensor([[100.,-20.,30.],[100.01,-19.96,30.01],[100.09,-19.92,30.04]],dtype=torch.float64)
    trajectory=SE3Trajectory(times,positions,quats)
    camera=CameraTrajectory(trajectory,torch.eye(3,dtype=torch.float64),8,8,pose_space='c2w')
    for t in (0.,1e-5,.049,.1,.100001,.229,.23):
        monkeypatch.setenv('EVENTGS_CPU_POSE_BACKEND','torch');value,derivative=trajectory.sample_with_tangent(t)
        cam,tangent=camera.sample_with_tangent(t)
        monkeypatch.setenv('EVENTGS_CPU_POSE_BACKEND','numpy');actual,actual_derivative=trajectory.sample_with_tangent(t)
        actual_cam,actual_tangent=camera.sample_with_tangent(t)
        assert torch.allclose(actual,value,atol=1e-12,rtol=1e-12)
        assert torch.allclose(actual_derivative,derivative,atol=1e-11,rtol=1e-11)
        assert torch.allclose(actual_cam.world_to_camera,cam.world_to_camera,atol=1e-11,rtol=1e-12)
        assert torch.allclose(actual_tangent.d_world_to_camera_dt,tangent.d_world_to_camera_dt,atol=1e-10,rtol=1e-11)
    with pytest.raises(ValueError):trajectory.sample_with_tangent(.24)
