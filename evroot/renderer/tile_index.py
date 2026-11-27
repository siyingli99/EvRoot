"""Exact screen-tile candidate lists; no temporal approximation of geometry."""
from __future__ import annotations

from dataclasses import dataclass
import os
import torch
from torch import Tensor


# gsplat 1.3.0 defines raster support by intersection with 16x16 tiles.  A
# smaller launch tile may improve sparse-query granularity, but it must inherit
# its parent 16x16 candidate set or the rendered function itself changes.
GSPLAT_CULL_TILE_SIZE = 16


@dataclass
class TileIndex:
    bounds: Tensor
    order: Tensor
    offsets: Tensor
    indices: Tensor
    width: int
    height: int
    tile_size: int
    selected_parents: Tensor | None = None

    def candidate_range(self, launch_tile: int):
        nx = (self.width+self.tile_size-1)//self.tile_size
        parent_nx = (self.width+GSPLAT_CULL_TILE_SIZE-1)//GSPLAT_CULL_TILE_SIZE
        x, y = launch_tile % nx, launch_tile // nx
        parent = (y*self.tile_size//GSPLAT_CULL_TILE_SIZE)*parent_nx + x*self.tile_size//GSPLAT_CULL_TILE_SIZE
        return self.indices[self.offsets[parent]:self.offsets[parent+1]]


def tile_bounds(proj, height: int, width: int, tile_size: int) -> Tensor:
    order = proj["order"]
    if 'projected_tile_bounds' in proj:return proj['projected_tile_bounds'][order]
    u, v, r = (proj[k][order] for k in ("u", "v", "radius"))
    valid = proj["valid"][order] & (r > 0) & torch.isfinite(u + v + r)
    cull = GSPLAT_CULL_TILE_SIZE
    cull_nx, cull_ny = (width + cull - 1) // cull, (height + cull - 1) // cull
    parent = torch.stack((torch.floor((u-r)/cull).clamp(0, cull_nx),
                          torch.floor((v-r)/cull).clamp(0, cull_ny),
                          torch.ceil((u+r)/cull).clamp(0, cull_nx),
                          torch.ceil((v+r)/cull).clamp(0, cull_ny)), dim=-1)
    # Store each stock parent only once, even for smaller launch tiles.
    bounds = parent.to(torch.int32)
    return torch.where(valid[:, None], bounds, torch.zeros_like(bounds))


# Explicit allocation budget of the tile index (number of Gaussian x tile intersections).
# Full-resolution M3ED (1280x720) needs more than the 16M default; the budget is raised
# explicitly via EVENTGS_MAX_TILE_INTERSECTIONS (experiments/configs/paper_r6/m3ed_r6.yaml renderer_env).
# It only changes whether a frame can be indexed, never the rendered values.
def default_max_intersections() -> int:
    import os
    return int(os.environ.get('EVENTGS_MAX_TILE_INTERSECTIONS', 16_000_000))


def build_tile_index(proj, height: int, width: int, tile_size: int = 16,
                     previous: TileIndex | None = None,
                     max_intersections: int | None = None,
                     selected_parents: Tensor | None = None) -> tuple[TileIndex, bool]:
    """Reuse only when exact membership AND the full depth order are unchanged.

    Fresh projected values/tangents are always used.  Reuse never extrapolates
    radiance, geometry, or visibility.  The allocation limit fails explicitly.
    """
    bounds = tile_bounds(proj, height, width, tile_size)
    order = proj["order"]
    covered = previous is not None and (previous.selected_parents is None or
        (selected_parents is not None and bool(torch.isin(selected_parents,previous.selected_parents).all())))
    if (covered and (previous.height, previous.width, previous.tile_size)
            == (height, width, tile_size) and torch.equal(previous.order, order)
            and torch.equal(previous.bounds, bounds)):
        return previous, True
    return build_tile_index_from_bounds(bounds,order,height,width,tile_size,max_intersections,
        selected_parents=selected_parents),False


def build_tile_index_from_bounds(bounds,order,height,width,tile_size=16,max_intersections=None,
                                 selected_parents=None):
    """Build a parent-tile index from certified rectangles, preserving order."""
    nx, ny = (width+GSPLAT_CULL_TILE_SIZE-1)//GSPLAT_CULL_TILE_SIZE, (height+GSPLAT_CULL_TILE_SIZE-1)//GSPLAT_CULL_TILE_SIZE
    # Sparse queries do not need the unrequested screen's intersections. The
    # original global depth ranks remain unchanged. Bound the N x K temporary;
    # wide queries fall back to the exact full-screen construction below.
    if selected_parents is not None:
        selected_parents=torch.unique(selected_parents.to(device=order.device,dtype=torch.int64),sorted=True)
        if selected_parents.numel() and (int(selected_parents.min())<0 or int(selected_parents.max())>=nx*ny):
            raise ValueError('Requested parent tile outside sensor')
        if (selected_parents.numel()>=nx*ny or
                len(bounds)*selected_parents.numel()>16_000_000):
            selected_parents=None
    if selected_parents is not None:
        px,py=selected_parents.remainder(nx),selected_parents//nx
        member=(bounds[:,0,None]<=px)&(px<bounds[:,2,None])
        member&=(bounds[:,1,None]<=py)&(py<bounds[:,3,None])
        ranks,columns=torch.where(member)
        tile=selected_parents[columns]
        total=ranks.numel()
    else:
        sizes = (bounds[:, 2:] - bounds[:, :2]).to(torch.int64)
        counts = sizes[:, 0] * sizes[:, 1]
        total = int(counts.sum().item())
    if max_intersections is None:
        max_intersections = default_max_intersections()
    if total > max_intersections:
        raise RuntimeError(f"tile index needs {total} intersections; limit={max_intersections}; "
                           "raise the explicit memory budget or reduce scene/resolution")
    if selected_parents is None:
        ranks = torch.repeat_interleave(torch.arange(order.numel(), device=order.device),
                                        counts, output_size=total)
        starts = counts.cumsum(0) - counts
        local = torch.arange(total, device=order.device) - starts[ranks]
        sx = sizes[ranks, 0].clamp_min(1)
        tile = (bounds[ranks, 1].long() + local // sx) * nx + bounds[ranks, 0].long() + local % sx
    # Rank is the existing front-to-back order, including its tie convention.
    keys = (tile << 32) | ranks
    sorted_keys = torch.sort(keys).values
    indices = (sorted_keys & 0xffffffff).to(torch.int32)
    if os.environ.get('EVENTGS_INDEX_OFFSETS','bincount')=='searchsorted':
        # Keys already group tile then depth rank. Lower bounds give the
        # identical CSR offsets, including empty tiles, without bincount's
        # implicit host synchronization for its dynamic output size.
        boundaries=torch.arange(nx*ny+1,device=order.device,dtype=torch.int64)<<32
        offsets=torch.searchsorted(sorted_keys,boundaries)
    else:
        per_tile = torch.bincount(tile, minlength=nx*ny)
        offsets = torch.cat((per_tile.new_zeros(1), per_tile.cumsum(0)))
    return TileIndex(bounds, order.clone(), offsets, indices, width, height, tile_size,selected_parents)
