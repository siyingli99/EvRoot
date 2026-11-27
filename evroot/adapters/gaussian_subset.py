from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
from torch import Tensor

from evroot.adapters.gaussian_uid import GaussianUID, assert_unique, sort_uids, uid_list_hash


@dataclass
class GaussianSubset:
    """Fixed Gaussian UID set for an entire simulation interval."""

    uids: List[GaussianUID]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.uids = sort_uids(self.uids)
        assert_unique(self.uids)

    @property
    def uid_hash(self) -> str:
        return uid_list_hash(self.uids)

    def __len__(self) -> int:
        return len(self.uids)

    def background_uids(self) -> List[GaussianUID]:
        return [u for u in self.uids if u.node_type == "background"]

    def actor_uids(self) -> List[GaussianUID]:
        return [u for u in self.uids if u.node_type == "actor"]

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        uid_dicts = [u.to_dict() for u in self.uids]
        (directory / "uids.json").write_text(json.dumps(uid_dicts, indent=2))
        meta = dict(self.metadata)
        meta["ordered_uid_hash"] = self.uid_hash
        meta["selected_count"] = len(self.uids)
        meta["background_count"] = len(self.background_uids())
        meta["actor_count"] = len(self.actor_uids())
        (directory / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))
        # compact tensor pack: type code, hashed node id, local index
        type_code = torch.tensor(
            [0 if u.node_type == "background" else 1 for u in self.uids], dtype=torch.int16
        )
        local = torch.tensor([u.local_index for u in self.uids], dtype=torch.int64)
        torch.save({"type_code": type_code, "local_index": local, "uids": uid_dicts}, directory / "ids.pt")

    @classmethod
    def load(cls, directory: str | Path) -> "GaussianSubset":
        directory = Path(directory)
        uid_dicts = json.loads((directory / "uids.json").read_text())
        meta = {}
        mp = directory / "metadata.json"
        if mp.exists():
            meta = json.loads(mp.read_text())
        uids = [GaussianUID.from_dict(d) for d in uid_dicts]
        return cls(uids=uids, metadata=meta)

    @staticmethod
    def select_topk_by_score(
        scored: Sequence[tuple[GaussianUID, float]],
        background_topk: int,
        actor_topk: int,
    ) -> "GaussianSubset":
        bg = [(u, s) for u, s in scored if u.node_type == "background"]
        ac = [(u, s) for u, s in scored if u.node_type == "actor"]
        # score desc, UID asc tie-break
        bg.sort(key=lambda z: (-z[1], z[0]))
        ac.sort(key=lambda z: (-z[1], z[0]))
        chosen = [u for u, _ in bg[:background_topk]] + [u for u, _ in ac[:actor_topk]]
        return GaussianSubset(uids=chosen)
