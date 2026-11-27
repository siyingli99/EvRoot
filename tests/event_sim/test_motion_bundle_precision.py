import torch
from evroot.adapters.motion_bundle import MotionBundle,invert_se3_batch


def test_motion_bundle_roundtrip_preserves_sub_fp32_camera_motion(tmp_path):
    poses=torch.eye(4,dtype=torch.float64).repeat(2,1,1)
    poses[:,0,3]=torch.tensor([169.26818,169.2681801],dtype=torch.float64)
    bundle=MotionBundle(torch.tensor([0.,.0025],dtype=torch.float64),poses,invert_se3_batch(poses),
        torch.eye(3,dtype=torch.float64),1280,720,.0025)
    bundle.save(tmp_path)
    restored=MotionBundle.load(tmp_path)
    assert restored.c2w.dtype==restored.w2c.dtype==restored.intrinsics.dtype==torch.float64
    assert torch.equal(restored.c2w,poses)
    assert restored.c2w[1,0,3]!=restored.c2w[0,0,3]


def test_legacy_float32_motion_bundle_remains_unchanged(tmp_path):
    poses=torch.eye(4).repeat(2,1,1)
    bundle=MotionBundle(torch.tensor([0.,1.]),poses,poses.clone(),torch.eye(3),8,8,1.)
    bundle.save(tmp_path);restored=MotionBundle.load(tmp_path)
    assert restored.c2w.dtype==torch.float32 and torch.equal(restored.c2w,poses)
