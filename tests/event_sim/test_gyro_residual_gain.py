import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from evroot.adapters.imu_trajectory import scale_gyro_residual


def test_gyro_gain_preserves_coarse_knots_identity_and_world_imu_origin():
    coarse=np.repeat(np.eye(4)[None],3,axis=0)
    dense=coarse.copy();dense[:,:3,:3]=Rotation.from_rotvec([[0,0,0],[.001,.002,-.001],[0,0,0]]).as_matrix()
    dense[:,:3,3]=[10.,-4.,2.]
    assert np.array_equal(scale_gyro_residual(dense,coarse,1.),dense)
    lever=np.array([.1,-.06,.01])
    actual=scale_gyro_residual(dense,coarse,2.,camera_from_imu_translation=lever)
    assert np.allclose(actual[[0,2]],dense[[0,2]],atol=1e-14)
    assert np.allclose(Rotation.from_matrix(actual[1,:3,:3]).as_rotvec(),[.002,.004,-.002],atol=1e-14)
    assert np.allclose(actual[:,:3,3]+(actual[:,:3,:3]@lever[:,None])[...,0],
        dense[:,:3,3]+(dense[:,:3,:3]@lever[:,None])[...,0],atol=1e-14)
    with pytest.raises(ValueError):scale_gyro_residual(dense,coarse,-1.)
