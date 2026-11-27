"""Small compositing weights can change a threshold event near its boundary."""
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_weak_depth_swap_changes_signature_with_same_dominant_and_count(dtype):
    from evroot.renderer.cuda import _C
    # A bright/gray weak pair behind the same dominant surface: both weights
    # are below the old .01 signature cutoff, but their order changes Y.
    p=torch.zeros((3,14),device='cuda',dtype=dtype)
    p[:,:2]=.5;p[:,4]=p[:,6]=1
    p[:,10]=p.new_tensor([.5,.9,.1]);p[:,12]=p.new_tensor([.5,.004,.006])
    results=[]
    for order in ([0,1,2],[0,2,1]):
        ids=torch.tensor(order,device='cuda',dtype=torch.int64)
        results.append(_C.composite_tiled(p[ids].contiguous(),ids,
            torch.tensor([0,3],device='cuda'),torch.arange(3,device='cuda',dtype=torch.int32),
            torch.tensor([0],device='cuda'),1,1,8,.999,0.,1e-5,0.,True,1,1e-5,False))
    a,b=results
    assert a[4].item()==b[4].item()==3 and a[5].item()==b[5].item()==0
    assert abs(float(a[0]-b[0]))>1e-6
    assert a[6].item()!=b[6].item(), 'Weak contributing order is a visibility cue too'


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_120_weak_swap_is_a_visibility_bracket_without_relaxing_quality(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA required')
    from evroot.renderer.render_types import TangentRenderOutput
    from evroot.sensor.event_state import EventState
    from evroot.time_models.event_time import EventTimeConfig,simulate_event_time
    from evroot.time_models.hermite import hermite_eval,hermite_eval_derivative
    h=1.220703125e-7
    values=(-1.4666806756452162,-1.4666731264143547,-1.4666731800242394)
    rates=(-.8780857632337529,-.8783453154903479,-.8783434125821221)
    class Renderer:
        report_order=False
        def __call__(self,t,*,tile_ids=None):
            half=min(1,int(t>=h/2));s=(t-half*h/2)/(h/2)
            args=[torch.tensor([[v]],device=device,dtype=torch.float64) for v in
                  (values[half],rates[half],values[half+1],rates[half+1])]
            L=hermite_eval(s,*args,h/2);D=hermite_eval_derivative(s,*args,h/2)/(h/2);z=torch.zeros_like(L)
            signature=z.int()+int(self.report_order and t>=h/4)
            return TangentRenderOutput(L,D,z+1,z,z.int()+504,
                dominant_contributor=z.int()+1581685,visibility_signature=signature)
    renderer=Renderer();R=torch.tensor([[-1.2666813373565673]],device=device,dtype=torch.float64)
    state=EventState(R.clone(),torch.zeros_like(R),True)
    cfg=EventTimeConfig(base_dt=h,min_dt=h,time_error_tolerance=2e-6,visibility_bracket_dt=2e-6,zero_event_guard=True)
    with pytest.raises(RuntimeError,match='quality unresolved'):
        simulate_event_time(renderer,start_time=0,end_time=h,cfg=cfg,initial_state=state)
    renderer.report_order=True
    events,result,diag=simulate_event_time(renderer,start_time=0,end_time=h,cfg=cfg,initial_state=state)
    assert len(events)==0 and torch.equal(result.reference_signal,R)
    assert diag.n_visibility_bracket_pixels==1 and diag.n_quality_unresolved_pixels==0
