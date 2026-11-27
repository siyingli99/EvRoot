import tempfile
from pathlib import Path

import torch

from evroot.adapters.scene_adapter import make_synthetic_moving_gaussian_scene
from evroot.inference import run_event_time_inference
from evroot.io.event_reader import read_events


def test_chunked_production_inference_writes_valid_stream():
    if not torch.cuda.is_available():
        return
    scene = make_synthetic_moving_gaussian_scene(width=32, height=24, duration=.006, device="cpu")
    with tempfile.TemporaryDirectory() as directory:
        result = run_event_time_inference(
            scene,
            directory,
            start_time=0,
            end_time=.006,
            width=32,
            height=24,
            chunk_duration=.002,
            event_time={
                "base_dt": 5e-4,
                "min_dt": 1.953125e-6,
                "max_subdivision_depth": 8,
                "time_error_tolerance": 1e-5,
                "visibility_bracket_dt": 1e-5,
            },
        )
        batch, attrs = read_events(Path(directory) / "events.h5")
        assert result["status"] == "complete"
        assert result["event_count"] == len(batch)
        assert attrs["event_count"] == len(batch)
        assert len(result["chunks"]) == 3
        assert result["computed_chunks"] == 3
        assert result["resumed_chunks"] == 0
        assert (Path(directory) / "terminal_state.npz").is_file()
        resumed = run_event_time_inference(
            scene,
            directory,
            start_time=0,
            end_time=.006,
            width=32,
            height=24,
            chunk_duration=.002,
            event_time={
                "base_dt": 5e-4,
                "min_dt": 1.953125e-6,
                "max_subdivision_depth": 8,
                "time_error_tolerance": 1e-5,
                "visibility_bracket_dt": 1e-5,
            },
        )
        resumed_batch, _ = read_events(Path(directory) / "events.h5")
        assert resumed["computed_chunks"] == 0
        assert resumed["resumed_chunks"] == 3
        assert torch.equal(batch.x, resumed_batch.x)
        assert torch.equal(batch.y, resumed_batch.y)
        assert torch.equal(batch.p, resumed_batch.p)
        assert torch.equal(batch.t, resumed_batch.t)
