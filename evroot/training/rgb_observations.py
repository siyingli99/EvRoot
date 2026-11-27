"""Explicit RGB observation policies, including synchronized stereo."""


def partition_rgb_rows(rows,validation_every=5,observation_policy='temporal_holdout'):
    """Return train, selection, and event-test-time RGB diagnostic rows.

    In known_scene the third group may overlap the first two. It must NOT be
    reported as held-out RGB; only the real test events remain held out.
    """
    if validation_every<2:raise ValueError('RGB validation period must be >=2')
    if observation_policy not in {'temporal_holdout','known_scene'}:raise ValueError('Unknown RGB observation policy')
    available=[row for row in rows if observation_policy=='known_scene' or not row['excluded']]
    times=sorted({row['time'] for row in available})
    if len(times)<8:raise ValueError('Need at least eight nonexcluded RGB timestamps; increase context')
    selected=set(times[::validation_every])
    return ([r for r in available if r['time'] not in selected],
            [r for r in available if r['time'] in selected],
            [r for r in rows if r['excluded']])


def joint_rgb_rows(rows,selection_intervals,*,observation_policy='temporal_holdout',gap_s=.02):
    """Keep both stereo views in one temporal role; never train on selection.

    The legacy strict policy is preserved. The new known-scene protocol also
    removes a 20 ms RGB training neighbourhood around event selection time.
    This function does not access events or alter event observation intervals.
    """
    if observation_policy not in {'temporal_holdout','known_scene'} or gap_s<0:
        raise ValueError('Invalid joint RGB observation policy')
    validation=[r for r in rows if any(a-1e-9<=r['time']<=b+1e-9 for a,b in selection_intervals)]
    margin=gap_s if observation_policy=='known_scene' else 0.
    training=[r for r in rows if not any(a-margin-1e-9<=r['time']<=b+margin+1e-9 for a,b in selection_intervals)]
    return training,validation


def temporal_rgb_pairs(rows,max_gap):
    """Pair times inside each camera; a stereo pair is never temporal motion."""
    if max_gap<=0:raise ValueError('Positive temporal pair gap required')
    previous={};pairs=[]
    for index,row in sorted(enumerate(rows),key=lambda item:item[1]['time']):
        camera=row.get('camera','left')
        if camera in previous:
            before=previous[camera];gap=row['time']-rows[before]['time']
            if 0<gap<=max_gap:pairs.append((before,index))
        previous[camera]=index
    return pairs
