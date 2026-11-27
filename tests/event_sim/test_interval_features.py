import pytest
import torch
from evroot.time_models.interval_features import interval_features,compiled_interval_features


@pytest.mark.parametrize('n',[1,137])
@pytest.mark.parametrize('amplitude',[.001,1.])
def test_fused_interval_features_preserve_all_classification_masks(n,amplitude):
    if not torch.cuda.is_available():pytest.skip('CUDA required')
    generator=torch.Generator(device='cuda').manual_seed(624)
    def sample():
        signal=torch.randn(n,device='cuda',generator=generator)*amplitude
        count=torch.randint(0,10,(n,),device='cuda',generator=generator,dtype=torch.int32)
        return dict(log_luminance=signal,dlog_luminance_dt=signal*71,alpha=signal.abs(),
            dominant_contributor=count,visibility_signature=count,contributor_count=count,
            potential_contributor_count=count+1)
    a,b,m=sample(),sample(),sample();ref=torch.zeros(n,device='cuda',dtype=torch.float64)
    controls=torch.tensor([.2,.15,2.,.025,.008],device='cuda',dtype=torch.float64)
    for h in (.004,.00025):
        eager=interval_features(a,b,m,ref,h,controls,True)
        actual=compiled_interval_features()(a,b,m,ref,torch.tensor(h,device='cuda',dtype=torch.float64),controls,True)
        for x,y in zip(eager,actual):
            if isinstance(x,bool):assert x==y
            elif x.dtype==torch.bool:assert torch.equal(x,y)
            else:assert torch.allclose(x,y,atol=1e-12,rtol=1e-12)
