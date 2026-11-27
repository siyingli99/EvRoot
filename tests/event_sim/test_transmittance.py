"""Early termination must not introduce large, unmodelled radiance jumps."""
import math
import pytest
import torch


def _render(opacity, rate, colors, policy, background=0.,compute_potential=True):
    from evroot.renderer.cuda import _C
    n=len(opacity)
    packed=torch.zeros((n,14),dtype=torch.float64,device='cuda')
    packed[:,:2]=.5  # Pixel is exactly at all projected centers.
    packed[:,4]=packed[:,6]=1
    packed[:,10]=colors
    packed[:,12]=opacity
    packed[:,13]=rate
    identities=torch.arange(n,device='cuda')
    offsets=torch.tensor([0,n],device='cuda')
    indices=identities.int()
    tiles=torch.tensor([0],device='cuda')
    out=_C.composite_tiled(packed,identities,offsets,indices,tiles,1,1,8,.999,background,1e-5,0.,False,policy,1e-5,compute_potential)
    rgb_data=torch.stack((packed[:,0],packed[:,1],packed[:,4],packed[:,5],packed[:,6],
        colors,colors,colors,opacity),-1).contiguous()
    rgb,alpha=_C.composite_rgb_tiled(rgb_data,offsets,indices,1,1,1e-5,False,policy,1e-5)
    return out,rgb[0,0,0],alpha[0,0]


def _reference(opacity, colors, background, policy):
    # Independent differentiable full sum, not the CUDA piecewise derivative.
    prefix=torch.cat((opacity.new_ones(1),torch.cumprod(1-opacity,0)))
    if policy==1:
        q=((prefix-1e-5)/1e-5).clamp(0,1)
        prefix=prefix*q.square()*(3-2*q)
    return ((prefix[:-1]-prefix[1:])*colors).sum()+prefix[-1]*background


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
@pytest.mark.parametrize('third',[.1,.25,.5,.75,.95])
def test_smooth_tail_matches_independent_autograd_and_rgb(third):
    a=torch.tensor([.99,.998,third,.7],device='cuda',dtype=torch.float64,requires_grad=True)
    rate=a.new_tensor([.0001,-.001,.03,-.02])
    colors=a.new_tensor([.1,.8,.3,.9])
    expected=_reference(a,colors,.6,1)
    expected_dt=(torch.autograd.grad(expected,a)[0]*rate).sum()
    out,rgb,alpha=_render(a.detach(),rate,colors,1,background=.6)
    assert torch.allclose(out[0].squeeze(),expected,atol=2e-15,rtol=1e-13)
    assert torch.allclose(out[1].squeeze(),expected_dt,atol=2e-14,rtol=1e-11)
    # RGB uses black background; scalar background is explicitly accounted for.
    assert torch.allclose(out[0].squeeze(),rgb+(1-alpha)*.6,atol=2e-15,rtol=1e-13)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
def test_crossing_gaussian_is_accumulated_and_old_jump_is_removed():
    colors=torch.tensor([.1,1.,.5],device='cuda',dtype=torch.float64)
    rate=torch.zeros_like(colors)
    old=[];new=[]
    for offset in (-1e-8,1e-8):
        a=colors.new_tensor([.99675,1-1e-4/.00325+offset,.8])
        for policy,values in ((0,old),(1,new)):
            out,_,_=_render(a,rate,colors,policy)
            values.append(float(out[0]))
        assert abs(new[-1]-float(_reference(a,colors,0.,2)))<2e-5
    assert abs(old[1]-old[0])>.003
    assert abs(new[1]-new[0])<1e-9


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
def test_smooth_tail_conserves_white_radiance_and_full_mode_has_no_cutoff():
    a=torch.tensor([.999,.98,.3,.8],device='cuda',dtype=torch.float64)
    rate=a.new_tensor([.0001,-.001,.03,-.02])
    for policy in (1,2):
        out,_,_=_render(a,rate,torch.ones_like(a),policy,background=1.)
        assert abs(float(out[0])-1)<2e-15
        assert abs(float(out[1]))<2e-15
    colors=a.new_tensor([.2,.8,.4,.6])
    out,_,_=_render(a,rate,colors,2)
    assert torch.allclose(out[0].squeeze(),_reference(a,colors,0.,2),atol=2e-15,rtol=0)


@pytest.mark.parametrize('value',['nan','inf','0','-1','.2'])
def test_invalid_transmittance_cutoff_is_rejected(monkeypatch,value):
    from evroot.renderer.transmittance import transmittance_settings
    monkeypatch.setenv('EVENTGS_TRANSMITTANCE_EPS',value)
    with pytest.raises(ValueError,match='finite'):
        transmittance_settings()


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
def test_unused_potential_work_does_not_change_signal_or_visibility():
    a=torch.tensor([.99,.998,.3,.7],device='cuda',dtype=torch.float64)
    rate=a.new_tensor([.0001,-.001,.03,-.02]);colors=a.new_tensor([.1,.8,.3,.9])
    eager,_,_=_render(a,rate,colors,1,compute_potential=True)
    deferred,_,_=_render(a,rate,colors,1,compute_potential=False)
    assert all(torch.equal(x,y) for x,y in zip(eager[:7],deferred[:7]))
    assert float(eager[7])>0 and float(deferred[7])==0
