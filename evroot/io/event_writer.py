from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import h5py
import numpy as np
import torch

from evroot.io.metadata import EventStreamMetadata
from evroot.sensor.event_state import EventBatch, sort_events_stable


class EventWriter:
    """Chunked HDF5 event writer; does not keep all events in memory."""

    def __init__(
        self,
        path: str | Path,
        metadata: EventStreamMetadata,
        compression: str = "gzip",
        chunk_size: int = 65536,
        assume_sorted_chunks: bool = False,
    ):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.metadata = metadata
        self.compression = compression if compression else None
        if self.compression == "":
            self.compression = None
        self.chunk_size = chunk_size
        self.assume_sorted_chunks = bool(assume_sorted_chunks)
        self._last_timestamp: float | None = None
        self._count = 0
        self._file = h5py.File(self.path, "w")
        g = self._file.create_group("events")
        chunks = (chunk_size,)
        g.create_dataset(
            "x",
            shape=(0,),
            maxshape=(None,),
            dtype="uint16",
            chunks=chunks,
            compression=self.compression,
        )
        g.create_dataset(
            "y",
            shape=(0,),
            maxshape=(None,),
            dtype="uint16",
            chunks=chunks,
            compression=self.compression,
        )
        g.create_dataset(
            "t",
            shape=(0,),
            maxshape=(None,),
            dtype="float64",
            chunks=chunks,
            compression=self.compression,
        )
        g.create_dataset(
            "p",
            shape=(0,),
            maxshape=(None,),
            dtype="int8",
            chunks=chunks,
            compression=self.compression,
        )
        self._update_attrs()

    def _update_attrs(self) -> None:
        self.metadata.event_count = self._count
        for k, v in self.metadata.to_hdf5_attrs().items():
            self._file.attrs[k] = v

    def append(self, batch: EventBatch) -> None:
        if batch.empty():
            return
        if self.assume_sorted_chunks:
            t = batch.t.detach()
            if bool((t[1:] < t[:-1]).any()):
                raise ValueError("assume_sorted_chunks received an unsorted batch")
            first = float(t[0])
            if self._last_timestamp is not None and first < self._last_timestamp:
                raise ValueError("event chunk timestamp precedes the previous chunk")
            self._last_timestamp = float(t[-1])
        n = len(batch)
        g = self._file["events"]
        old = self._count
        new = old + n
        for name, arr in (
            ("x", batch.x.detach().cpu().numpy().astype(np.uint16)),
            ("y", batch.y.detach().cpu().numpy().astype(np.uint16)),
            ("t", batch.t.detach().cpu().numpy().astype(np.float64)),
            ("p", batch.p.detach().cpu().numpy().astype(np.int8)),
        ):
            g[name].resize((new,))
            g[name][old:new] = arr
        self._count = new
        self._update_attrs()

    def _sort_in_place(self) -> None:
        if self._count <= 1:
            return
        g = self._file["events"]
        batch = EventBatch(
            x=torch.from_numpy(np.array(g["x"], dtype=np.uint16)),
            y=torch.from_numpy(np.array(g["y"], dtype=np.uint16)),
            t=torch.from_numpy(np.array(g["t"], dtype=np.float64)),
            p=torch.from_numpy(np.array(g["p"], dtype=np.int8)),
        )
        sorted_b = sort_events_stable(batch)
        g["x"][:] = sorted_b.x.numpy()
        g["y"][:] = sorted_b.y.numpy()
        g["t"][:] = sorted_b.t.numpy()
        g["p"][:] = sorted_b.p.numpy()

    def close(self) -> None:
        if not self.assume_sorted_chunks:
            self._sort_in_place()
        self._update_attrs()
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


# Re-export canonical EventReader from event_reader (single API).
from evroot.io.event_reader import EventReader  # noqa: E402

