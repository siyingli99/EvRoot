import pytest
import torch


def projection():
    return dict(u=torch.tensor([2.,20.,35.]),v=torch.tensor([5.,20.,30.]),
        radius=torch.tensor([25.,10.,5.]),valid=torch.ones(3,dtype=torch.bool),
        order=torch.tensor([2,0,1]))


def test_requested_parent_index_preserves_depth_order_without_unused_pairs():
    from evroot.renderer.tile_index import build_tile_index
    p=projection();full,_=build_tile_index(p,48,64)
    partial,_=build_tile_index(p,48,64,selected_parents=torch.tensor([0,5,0]))
    assert partial.indices.numel()<full.indices.numel()
    for parent in (0,5):
        assert torch.equal(partial.candidate_range(parent),full.candidate_range(parent))
    assert partial.selected_parents.tolist()==[0,5]
    assert partial.candidate_range(11).numel()==0
    reused,hit=build_tile_index(p,48,64,previous=partial,selected_parents=torch.tensor([0]))
    assert hit and reused is partial
    expanded,hit=build_tile_index(p,48,64,previous=partial,selected_parents=torch.tensor([11]))
    assert not hit
    assert torch.equal(expanded.candidate_range(11),full.candidate_range(11))


def test_empty_request_does_not_consume_full_screen_intersection_budget():
    from evroot.renderer.tile_index import build_tile_index
    p=projection()
    empty,_=build_tile_index(p,48,64,selected_parents=torch.empty(0,dtype=torch.int64),max_intersections=1)
    assert empty.indices.numel()==0
    with pytest.raises(RuntimeError,match='intersections'):
        build_tile_index(p,48,64,max_intersections=1)
    with pytest.raises(ValueError,match='outside sensor'):
        build_tile_index(p,48,64,selected_parents=torch.tensor([-1]))


@pytest.mark.parametrize('launch_tile',[8,16])
def test_partial_preparation_can_expand_to_other_tiles_then_full_frame(monkeypatch,launch_tile):
    if not torch.cuda.is_available():pytest.skip('CUDA required')
    from evroot.adapters.scene_adapter import make_synthetic_actor_scene
    from evroot.renderer.cuda_tangent_rasterizer import CudaTangentRasterizer
    scene=make_synthetic_actor_scene(width=64,height=48,duration=.05)
    args=scene.sample_with_tangent(.02)
    monkeypatch.setenv('EVENTGS_RENDER_PRECISION','mixed')
    monkeypatch.setenv('EVENTGS_SUPPORT_POLICY','smooth')
    monkeypatch.setenv('EVENTGS_SPARSE_TILE_INDEX','0')
    reference=CudaTangentRasterizer(tile_size=launch_tile,compile_projection=False)(*args)
    monkeypatch.setenv('EVENTGS_SPARSE_TILE_INDEX','1')
    renderer=CudaTangentRasterizer(tile_size=launch_tile,compile_projection=False)
    prepared=renderer.prepare(*args)
    nx=(64+launch_tile-1)//launch_tile
    for tile_ids in (torch.tensor([0],device='cuda'),torch.tensor([nx+2],device='cuda'),None):
        actual=renderer.render_prepared(prepared,tile_ids=tile_ids)
        mask=torch.ones((48,64),device='cuda',dtype=torch.bool) if tile_ids is None else torch.zeros((48,64),device='cuda',dtype=torch.bool)
        if tile_ids is not None:
            for value in tile_ids.tolist():
                y,x=divmod(value,nx);mask[y*launch_tile:(y+1)*launch_tile,x*launch_tile:(x+1)*launch_tile]=True
        for name in ('log_luminance','dlog_luminance_dt','alpha','dalpha_dt',
                     'contributor_count','dominant_contributor','visibility_signature','potential_contributor_count'):
            assert torch.equal(getattr(actual,name)[mask],getattr(reference,name)[mask]),name
    assert prepared[0]['tile_index'].selected_parents is None
