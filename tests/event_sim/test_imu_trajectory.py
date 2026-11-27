import numpy as np
import pytest
from scipy.spatial.transform import Rotation, Slerp
from evroot.adapters.imu_trajectory import densify_with_gyro


def poses(rotations):
    out=np.tile(np.eye(4),(len(rotations),1,1))
    out[:,:3,:3]=rotations.as_matrix()
    out[:,0,3]=np.arange(len(rotations))
    return out


def test_constant_gyro_and_endpoint_closure_with_extrinsic():
    stamps=np.linspace(0,1,101)
    calibration=np.eye(4)
    calibration[:3,:3]=Rotation.from_rotvec([.4,-.2,.3]).as_matrix()
    rate=np.array([0.,0.,.2])
    gyro=np.tile(calibration[:3,:3].T@rate,(len(stamps),1))
    endpoints=poses(Rotation.from_rotvec([[0,0,0],rate]))
    times,dense,_=densify_with_gyro([0,1],endpoints,stamps,gyro,calibration)
    np.testing.assert_array_equal(dense[[0,-1]],endpoints)
    expected=Slerp([0,1],Rotation.from_matrix(endpoints[:,:3,:3]))(times).as_matrix()
    np.testing.assert_allclose(dense[:,:3,:3],expected,atol=1e-12)


def test_nonuniform_gyro_restores_subknot_motion_and_preserves_rig_origin():
    stamps=np.linspace(0,1,101)
    gyro=np.zeros((len(stamps),3));gyro[:,2]=.1*np.cos(2*np.pi*stamps)
    endpoints=poses(Rotation.identity(2))
    calibration=np.eye(4);calibration[:3,3]=[.1,-.05,.02]
    times,dense,report= densify_with_gyro([0,1],endpoints,stamps,gyro,calibration)
    np.testing.assert_array_equal(dense[[0,-1]],endpoints)
    assert report['residual_rotation_rad_max']>.01
    rig=dense[:,:3,3]+dense[:,:3,:3]@calibration[:3,3]
    expected=np.stack([times,np.zeros_like(times),np.zeros_like(times)],-1)+calibration[:3,3]
    np.testing.assert_allclose(rig,expected,atol=1e-12)


def test_imu_requires_coverage_and_strict_timestamps():
    endpoints=poses(Rotation.identity(2))
    with pytest.raises(ValueError,match='bracket'):
        densify_with_gyro([0,1],endpoints,[.1,.9],np.zeros((2,3)),np.eye(4))
    with pytest.raises(ValueError,match='increase'):
        densify_with_gyro([0,1],endpoints,[0,0,1],np.zeros((3,3)),np.eye(4))
