from evroot.training.rgb_observations import partition_rgb_rows,temporal_rgb_pairs,joint_rgb_rows
import pytest


def test_synchronized_views_never_cross_training_validation_or_test_exclusion():
    rows=[dict(time=i*.04,camera=c,excluded=i==7) for i in range(12) for c in ('left','right')]
    training,validation,heldout=partition_rgb_rows(rows)
    times=lambda values:{row['time'] for row in values}
    assert times(training).isdisjoint(times(validation))
    assert times(heldout).isdisjoint(times(training)|times(validation))
    for group in (training,validation,heldout):
        for t in times(group):assert {r['camera'] for r in group if r['time']==t}=={'left','right'}


def test_temporal_rgb_loss_pairs_stay_inside_the_same_camera():
    rows=[dict(time=t,camera=c) for t in (0.,.04,.08,.5) for c in ('left','right')]
    pairs=temporal_rgb_pairs(rows,.1)
    assert len(pairs)==4
    assert all(rows[a]['camera']==rows[b]['camera'] and 0<rows[b]['time']-rows[a]['time']<=.1 for a,b in pairs)


def test_known_scene_rgb_is_allowed_at_event_test_times_but_not_called_heldout():
    rows=[dict(time=i*.04,camera=c,excluded=i in (6,7)) for i in range(16) for c in ('left','right')]
    training,validation,diagnostic=partition_rgb_rows(rows,observation_policy='known_scene')
    assert len(training)+len(validation)==len(rows)
    assert {r['time'] for r in training}.isdisjoint({r['time'] for r in validation})
    assert all(r in training+validation for r in diagnostic)
    assert any(r['excluded'] for r in training)
    train,select=joint_rgb_rows(training+validation,[(0.,.08),(.52,.6)],observation_policy='known_scene')
    assert any(r['excluded'] for r in train)
    assert all(not any(a-.02-1e-9<=r['time']<=b+.02+1e-9 for a,b in [(0.,.08),(.52,.6)]) for r in train)
    for role in (train,select):
        for t in {r['time'] for r in role}:
            assert {r['camera'] for r in role if r['time']==t}=={'left','right'}


def test_known_rgb_policy_does_not_open_event_test_exclusions():
    from evroot.training.event_supervision import event_training_plan
    test=[(.25,.3)]
    plan=event_training_plan(0,1,test,bin_s=.005)
    rows=[dict(time=i*.04,camera='left',excluded=.15<=i*.04<.4) for i in range(25)]
    train,val,_=partition_rgb_rows(rows,observation_policy='known_scene')
    train,val=joint_rgb_rows(train+val,[(p['start_s'],p['end_s']) for p in plan if p['role']=='validation'],
        observation_policy='known_scene')
    assert any(.25<=r['time']<.3 for r in train)
    assert all(p['end_s']<=.15+1e-9 or p['start_s']>=.4-1e-9 for p in plan)


def test_unknown_rgb_policy_is_rejected():
    with pytest.raises(ValueError,match='policy'):partition_rgb_rows([],observation_policy='unknown')
