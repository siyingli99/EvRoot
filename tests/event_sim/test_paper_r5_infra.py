"""Round-5 formal-run infrastructure: sharding, signatures, locks, archives."""
import json

import pytest

from experiments.scripts.paper_r5 import common


def test_shards_partition_cells():
    cells = list(range(23))
    parts = [common.shard(cells, i, 4) for i in range(4)]
    assert sorted(x for p in parts for x in p) == cells
    assert all(not (set(a) & set(b)) for i, a in enumerate(parts) for b in parts[i + 1:])
    with pytest.raises(SystemExit):
        common.shard(cells, 4, 4)


def test_signature_depends_on_spec_and_files(tmp_path):
    f = tmp_path / 'cfg.yaml'; f.write_text('a: 1\n')
    s1 = common.signature(dict(x=1), [f], code='c')
    assert s1 == common.signature(dict(x=1), [f], code='c')
    assert s1 != common.signature(dict(x=2), [f], code='c')
    assert s1 != common.signature(dict(x=1), [f], code='d')
    f.write_text('a: 2\n')
    assert s1 != common.signature(dict(x=1), [f], code='c')


def test_cell_status_refuses_mixed_protocols(tmp_path):
    cell = tmp_path / 'cell'; cell.mkdir()
    assert common.cell_status(cell, 'sig') == 'absent'
    (cell / 'x.npz').write_text('partial')
    assert common.cell_status(cell, 'sig') == 'partial'
    (cell / 'result.json').write_text(json.dumps(dict(status='complete', signature='old')))
    with pytest.raises(SystemExit):
        common.cell_status(cell, 'new')
    assert common.cell_status(cell, 'old') == 'complete'


def test_lock_is_exclusive_and_archive_keeps_data(tmp_path):
    cell = tmp_path / 'c'
    with common.CellLock(cell):
        with pytest.raises(BlockingIOError):
            common.CellLock(cell).__enter__()
    with common.CellLock(cell):   # released
        pass
    cell.mkdir(); (cell / 'keep.txt').write_text('1')
    moved = common.archive(cell, 'interrupted')
    assert not cell.exists() and (moved / 'keep.txt').read_text() == '1'


def test_run_cells_resume_and_failure(tmp_path):
    calls = []

    def worker(cell, d):
        calls.append(cell['key'])
        if cell['key'] == 'bad':
            raise RuntimeError('boom')
        (d / 'out.txt').write_text('ok')
        return dict(value=1)

    cells = [dict(key='good'), dict(key='bad')]
    git = dict(commit='x', formal=False)
    assert common.run_cells(cells, tmp_path, worker, files=[], git=git) == 1
    assert json.loads((tmp_path / 'bad' / 'result.json').read_text())['status'] == 'failed'
    calls.clear()
    common.run_cells(cells, tmp_path, worker, files=[], git=git)
    assert calls == []                                   # complete skipped, failed not retried by default
    common.run_cells(cells, tmp_path, worker, files=[], git=git, retry_failed=True)
    assert calls == ['bad'] and list(tmp_path.glob('bad.failed_*'))   # old failure archived, not deleted


def test_depth_training_resume_is_exact(tmp_path):
    import torch
    from evroot.sim2real.depth import TrainConfig, train_depth_resumable, load_net
    g = torch.Generator().manual_seed(0)
    tv = torch.randn(12, 5, 16, 16, generator=g).half(); td = torch.rand(12, 16, 16, generator=g) * 30 + 1
    vv, vd = tv[:4].clone(), td[:4].clone()
    cfg = TrainConfig(iterations=20, batch=2, width=8, seed=3, val_every=5, checkpoint_every=10)
    dev = torch.device('cpu')
    train_depth_resumable(tv, td, vv, vd, cfg, dev, tmp_path / 'a', log=lambda m: None)

    class Stop(Exception):
        pass

    def crash(msg):
        if 'val it 15' in msg:
            raise Stop()
    with pytest.raises(Stop):
        train_depth_resumable(tv, td, vv, vd, cfg, dev, tmp_path / 'b', log=crash)
    msgs = []
    train_depth_resumable(tv, td, vv, vd, cfg, dev, tmp_path / 'b', log=msgs.append)
    assert any('resumed at it 10' in m for m in msgs)
    a = load_net(tmp_path / 'a' / 'last.pt', 5, 8, dev); b = load_net(tmp_path / 'b' / 'last.pt', 5, 8, dev)
    assert max(float((p - q).abs().max()) for p, q in zip(a.parameters(), b.parameters())) == 0.0
