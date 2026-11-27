"""Conservative static-Gaussian candidates before sparse analytic projection."""
from collections import OrderedDict
from dataclasses import replace
import math
import os
import torch
from evroot.renderer.swept_frustum import static_swept_tile_bounds
from evroot.renderer.tile_index import build_tile_index_from_bounds


class SweptCandidateIndex:
    def __init__(self,scene,start,end,horizon,near=.1,max_bands=2,min_gaussians=32768,
                 max_selection_bytes=32*1024*1024):
        if not end>start or horizon<=0 or max_bands<1:
            raise ValueError('Positive candidate interval, horizon and cache bound required')
        self.scene,self.start,self.end,self.horizon=scene,float(start),float(end),float(horizon)
        self.near,self.max_bands=near,max_bands
        self.min_gaussians=min_gaussians
        self.cache=OrderedDict()
        self.static_ids=self.dynamic_ids=None
        self.builds=0
        self.full_gaussians=self.projected_gaussians=0
        self.selections=OrderedDict()
        self.max_selection_bytes=max_selection_bytes
        self.selection_cache_hits=0

    def select(self,primitives,timestamp,tile_ids,launch_tile,*,tile_key=None):
        if not self.start-1e-9<=timestamp<=self.end+1e-9:
            raise ValueError('Sparse projection queried outside its certified time interval')
        total=len(primitives.means3d)
        self.full_gaussians+=total
        bounded_geometry=(callable(getattr(self.scene,'swept_support_geometry',None))
            and getattr(self.scene,'use_swept_support_geometry',True))
        if tile_ids is None or total<self.min_gaussians or not (getattr(self.scene,'static_gaussian_attributes',False) or bounded_geometry):
            self.projected_gaussians+=total
            return None
        if self.static_ids is None:
            self.static_ids=torch.where(primitives.object_ids==-1)[0]
            self.dynamic_ids=torch.where(primitives.object_ids!=-1)[0]
        band=min(max(0,int(math.floor((float(timestamp)-self.start)/self.horizon))),
            max(0,int(math.ceil((self.end-self.start)/self.horizon))-1))
        key=(band,launch_tile,tile_key) if tile_key is not None else None
        if key is not None and key in self.selections:
            ids=self.selections.pop(key);self.selections[key]=ids
            self.selection_cache_hits+=1
            self.projected_gaussians+=len(ids)
            return ids
        if band not in self.cache:
            left=self.start+band*self.horizon;right=min(self.end,left+self.horizon)
            geometry_interval=(left,right)
            freeze=getattr(self.scene,'freeze_camera_at',None)
            if freeze is not None:left=right=float(freeze)
            if bounded_geometry:
                anchor,displacement=self.scene.swept_support_geometry(*geometry_interval)
                if len(anchor.means3d)!=total:raise RuntimeError('Bounded scene changed Gaussian identities')
                anchor=replace(anchor,**{key:value.to(primitives.means3d.device) for key,value in vars(anchor).items()})
                bounds=static_swept_tile_bounds(anchor,self.scene.camera_traj,left,right,near=self.near,
                    max_mean_displacement=displacement)
                identities=torch.arange(total,device=primitives.means3d.device)
                always_ids=identities[:0]
            else:
                static=replace(primitives,**{key:value[self.static_ids] for key,value in vars(primitives).items()})
                bounds=static_swept_tile_bounds(static,self.scene.camera_traj,left,right,near=self.near)
                identities=self.static_ids
                always_ids=self.dynamic_ids
            area=(bounds[:,2:].long()-bounds[:,:2]).prod(-1)
            # Large splats stay in an always-included set. This bounds index
            # memory without throwing away near-camera or sky Gaussians.
            max_intersections=32_000_000
            for limit in (64,32,16,8,4,2,1,0):
                global_mask=area>limit
                local_ids=torch.where(~global_mask)[0]
                if int(area[local_ids].sum())<=max_intersections:break
            index=build_tile_index_from_bounds(bounds[local_ids],identities[local_ids],
                self.scene.camera_traj.height,self.scene.camera_traj.width,max_intersections=max_intersections)
            self.cache[band]=(index,identities[global_mask],always_ids,bounds[global_mask])
            self.builds+=1
            while len(self.cache)>self.max_bands:self.cache.popitem(last=False)
        cached=self.cache.pop(band);self.cache[band]=cached
        index,global_ids,always_ids,global_bounds=cached
        W=index.width;nx=(W+launch_tile-1)//launch_tile;parent_nx=(W+15)//16
        parents=torch.unique((tile_ids//nx*launch_tile//16)*parent_nx+(tile_ids%nx*launch_tile//16))
        if global_ids.numel() and parents.numel() and os.environ.get('EVENTGS_FILTER_LARGE_CANDIDATES','0')=='1':
            # A large footprint need not be inserted into every parent list,
            # but it still has a certified rectangle. Reject it when that
            # rectangle misses the bounding box of ALL requested parents.
            # Gaps in the request box only add conservative false positives.
            px,py=parents.remainder(parent_nx),parents//parent_nx
            intersects=(global_bounds[:,0]<=px.max())&(global_bounds[:,2]>px.min())
            intersects&=(global_bounds[:,1]<=py.max())&(global_bounds[:,3]>py.min())
            global_ids=global_ids[intersects]
        starts=index.offsets[parents];counts=index.offsets[parents+1]-starts
        count=int(counts.sum())
        group=torch.repeat_interleave(torch.arange(len(parents),device=parents.device),counts,output_size=count)
        within=torch.arange(count,device=parents.device)-(counts.cumsum(0)-counts)[group]
        selected=index.order[index.indices[starts[group]+within].long()]
        ids=torch.unique(torch.cat((selected,global_ids,always_ids)),sorted=True)
        self.projected_gaussians+=len(ids)
        if key is not None and ids.numel()*ids.element_size()<=self.max_selection_bytes:
            self.selections[key]=ids
            while (len(self.selections)>64 or
                   sum(v.numel()*v.element_size() for v in self.selections.values())>self.max_selection_bytes):
                self.selections.popitem(last=False)
        return ids
