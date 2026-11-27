from pathlib import Path
import json
import cv2
import numpy as np
import pytest
import torch
from evroot.adapters.motion_bundle import MotionBundle
from evroot.adapters.real_trajectory import motion_bundle_to_camera_trajectory
from experiments.scripts.prepare_m3ed import _write_colmap_camera,_resume_manifest


def bundle(convention=None):
    K=torch.tensor([[100.,0.,7.2],[0.,110.,5.8],[0.,0.,1.]],dtype=torch.float64)
    pose=torch.eye(4,dtype=torch.float64).repeat(2,1,1)
    metadata={} if convention is None else {'intrinsics_convention':convention}
    return MotionBundle(torch.tensor([0.,1.]),pose,pose.clone(),K,16,12,1.,metadata=metadata)


def test_kalibr_ray_hits_its_integer_labelled_physical_pixel_center():
    b=bundle('opencv');raw=b.intrinsics.clone()
    index=np.array([4.,7.]);K=raw.numpy()
    point=np.array([[(index[0]-K[0,2])/K[0,0]*3,(index[1]-K[1,2])/K[1,1]*3,3.]])
    cv_pixel=cv2.projectPoints(point,np.zeros(3),np.zeros(3),K,np.zeros(4))[0].reshape(2)
    camera=motion_bundle_to_camera_trajectory(b,16,12)
    projected=(camera.intrinsics.double()@torch.from_numpy(point[0]))[:2]/point[0,2]
    # The renderer samples (x+.5,y+.5); labels/rectification remain OpenCV.
    assert np.allclose(projected.numpy()-.5,cv_pixel,atol=1e-12,rtol=0)
    assert torch.equal(b.intrinsics,raw), 'Keep the raw calibration for undistortion'


def test_resize_applies_convention_conversion_before_scaling_and_legacy_is_stable():
    b=bundle('opencv');expected=b.intrinsics.clone();expected[:2,2]+=.5;expected[0]*=2;expected[1]*=3
    assert torch.equal(b.scaled_intrinsics(32,36),expected)
    old=bundle();expected=old.intrinsics.clone();expected[0]*=2;expected[1]*=3
    assert torch.equal(old.scaled_intrinsics(32,36),expected)


def test_m3ed_colmap_camera_converts_calibrated_principal_point(tmp_path):
    destination=tmp_path/'cameras.txt'
    _write_colmap_camera(destination,[100.,110.,7.2,5.8],(16,12),np.zeros(4),'radtan')
    fields=destination.read_text().split()
    assert fields[:4]==['1','PINHOLE','16','12']
    assert list(map(float,fields[4:]))==[100.,110.,7.7,6.3]


def test_old_m3ed_camera_cache_is_not_silently_reused_or_overwritten(tmp_path):
    root=tmp_path/'sequence';(root/'trajectory').mkdir(parents=True)
    sparse=root/'colmap/sparse/0';sparse.mkdir(parents=True)
    (root/'manifest.json').write_text(json.dumps({'sequence':'sequence','reconstruction':{}}))
    for name in ('cameras.txt','images.txt','points3D.txt'):(sparse/name).write_text('old calibration\n')
    (root/'trajectory/manifest.json').write_text('{}')
    with pytest.raises(RuntimeError,match='pixel|convention'):
        _resume_manifest(tmp_path,'sequence',1,100.,300000)
    assert (sparse/'cameras.txt').read_text()=='old calibration\n'
