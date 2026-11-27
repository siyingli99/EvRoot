import numpy as np
import pytest
from evroot.baselines.float_native import load_float_input


def test_native_input_preserves_sub_uint8_contrast_and_validates_sensor_memory(tmp_path):
    frames=np.array([[[np.log(.2)]],[[np.log(.2001)]]],dtype=np.float32)
    path=tmp_path/'input.npz';np.savez(path,log_luminance=frames,times=[1.,1.001],initial_residual=[[.05]])
    actual,times,residual=load_float_input(path,.1,.2)
    assert np.array_equal(actual,frames) and actual[0,0,0]!=actual[1,0,0] and residual.item()==.05
    np.savez(path,log_luminance=frames,times=[1.,1.001],initial_residual=[[.1]])
    with pytest.raises(ValueError,match='threshold'):load_float_input(path,.1,.2)
    np.savez(path,log_luminance=frames,times=[1.,1.])
    with pytest.raises(ValueError,match='increasing'):load_float_input(path,.1,.2)
def test_memory_mapped_input_checks_actual_array_content(tmp_path):
    import json
    import numpy as np
    import pytest
    from evroot.baselines.float_native import load_float_input
    from evroot.evaluation.provenance import file_sha256
    arrays=dict(log_luminance=np.zeros((3,4,5),dtype=np.float32),times=np.array([0.,.1,.2]))
    description={'sha256':{}}
    for key,value in arrays.items():
        np.save(tmp_path/f'{key}.npy',value);description[key]=f'{key}.npy'
        description['sha256'][key]=file_sha256(tmp_path/f'{key}.npy')
    manifest=tmp_path/'input.json';manifest.write_text(json.dumps(description))
    values,times,residual=load_float_input(manifest,.1,.1)
    assert np.array_equal(values,arrays['log_luminance']) and residual is None
    changed=np.lib.format.open_memmap(tmp_path/'log_luminance.npy',mode='r+')
    changed[0,0,0]=1;changed.flush();del changed
    with pytest.raises(ValueError,match='Changed float input'):load_float_input(manifest,.1,.1)
