import numpy as np
from evroot.adapters.imu_trajectory import densify_translation_with_acceleration


def poses(times,position):
    p=np.broadcast_to(np.eye(4),(len(times),4,4)).copy();p[:,:3,3]=position
    return p


def test_static_specific_force_does_not_invent_motion():
    times=np.arange(21)*.1;dense=np.arange(2001)*.001
    coarse=poses(times,np.zeros((21,3)));base=poses(dense,np.zeros((2001,3)))
    result,info=densify_translation_with_acceleration(times,coarse,dense,base,dense,
        np.broadcast_to([0.,-9.81,0.],(len(dense),3)),np.eye(4))
    assert np.max(np.abs(result-base))<1e-12
    assert np.allclose(info['world_acceleration_offset'],[0,9.81,0],atol=1e-10)


def test_acceleration_recovers_within_knot_translation_and_keeps_coarse_positions():
    times=np.arange(21)*.1;dense=np.arange(2001)*.001;frequency=10.;amplitude=.002
    coarse=poses(times,np.zeros((21,3)));base=poses(dense,np.zeros((2001,3)))
    force=np.zeros((len(dense),3));force[:,1]=-9.81
    force[:,0]=-amplitude*(2*np.pi*frequency)**2*np.sin(2*np.pi*frequency*dense)
    result,info=densify_translation_with_acceleration(times,coarse,dense,base,dense,force,np.eye(4))
    expected=amplitude*np.sin(2*np.pi*frequency*dense)
    assert np.max(np.abs(result[:,0,3]-expected))<1e-6
    assert np.array_equal(result[::100],coarse)
    assert .0019<info['translation_residual_m_max']<.0021


def test_rotating_camera_lever_arm_does_not_create_imu_translation():
    from scipy.spatial.transform import Rotation
    times=np.arange(21)*.1;dense=np.arange(2001)*.001;lever=np.array([.1,-.06,.02])
    angles=.03*np.sin(2*np.pi*2*dense)
    rotation=Rotation.from_rotvec(np.column_stack((np.zeros_like(dense),np.zeros_like(dense),angles))).as_matrix()
    base=poses(dense,-(rotation@lever[...,None])[...,0]);base[:,:3,:3]=rotation
    extrinsic=np.eye(4);extrinsic[:3,3]=lever
    force=(rotation.transpose(0,2,1)@np.array([0.,-9.81,0.])[:,None])[...,0]
    result,_=densify_translation_with_acceleration(times,base[::100],dense,base,dense,force,extrinsic)
    assert np.max(np.abs(result-base))<1e-12
