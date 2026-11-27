from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Iterable, List, Sequence, Tuple


@dataclass(frozen=True, order=True)
class GaussianUID:
    """Stable identity independent of collect_gaussians() flatten order."""

    node_type: str  # "background" | "actor"
    node_id: str  # background or actor instance id
    local_index: int

    def key(self) -> Tuple[str, str, int]:
        return (self.node_type, self.node_id, int(self.local_index))

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "GaussianUID":
        return GaussianUID(
            node_type=str(d["node_type"]),
            node_id=str(d["node_id"]),
            local_index=int(d["local_index"]),
        )


def assert_unique(uids: Sequence[GaussianUID]) -> None:
    keys = [u.key() for u in uids]
    if len(keys) != len(set(keys)):
        raise AssertionError("GaussianUID list is not unique")


def uid_list_hash(uids: Sequence[GaussianUID]) -> str:
    """Deterministic hash of an ordered UID list."""
    payload = "\n".join(f"{u.node_type}|{u.node_id}|{u.local_index}" for u in uids)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def sort_uids(uids: Iterable[GaussianUID]) -> List[GaussianUID]:
    return sorted(uids, key=lambda u: (u.node_type, u.node_id, u.local_index))
