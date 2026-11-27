"""Resident Gaussian attributes with one packed rigid-motion upload per query."""
from dataclasses import replace
import os
import torch
from evroot.adapters.actor_trajectory import _quat_mul_wxyz,_omega_world_from_dR,static_background_tangents
from evroot.adapters.camera_trajectory import rotmat_to_quat
from evroot.renderer.render_types import GaussianPrimitives,GaussianTangents


def _transform(local,quaternion,opacity,actor_index,motions):
    p=motions[actor_index]
    R=p[:,:12].reshape(-1,3,4);D=p[:,12:24].reshape(-1,3,4)
    means=torch.stack([sum(R[:,j,k]*local[:,k] for k in range(3))+R[:,j,3] for j in range(3)],-1)
    means_dt=torch.stack([sum(D[:,j,k]*local[:,k] for k in range(3))+D[:,j,3] for j in range(3)],-1)
    q=_quat_mul_wxyz(p[:,24:28],quaternion)
    q=q/q.norm(dim=-1,keepdim=True).clamp_min(1e-12)
    omega_q=torch.cat((torch.zeros_like(p[:,:1]),p[:,28:31]),-1)
    q_dt=.5*_quat_mul_wxyz(omega_q,q)
    return means,means_dt,q,q_dt,opacity*p[:,31:32].to(opacity),opacity*p[:,32:33].to(opacity)


_compiled_transform=None


class ResidentPandasetScene:
    static_gaussian_attributes=True

    def __init__(self,source,device='cuda'):
        import os
        global _compiled_transform
        self.source,self.device=source,str(device)
        self.use_swept_support_geometry=os.environ.get('EVENTGS_RIGID_CANDIDATES','0')=='1'
        if self.device!='cuda':raise ValueError('Resident rigid execution requires CUDA')
        base=source
        while 'scene' in vars(base):base=vars(base)['scene']
        if base.subset is None:
            raise ValueError('Resident rigid execution requires a fixed Gaussian subset')
        self.base=base
        start=getattr(source,'start',float(base.camera_traj.se3_w2c.times[0]))
        parts,_,_=source.sample_parts_with_tangent(start)
        self.background=[]
        for primitive,_ in parts:
            if bool((primitive.object_ids==-1).all()):
                primitive=replace(primitive,**{k:v.to(device) for k,v in vars(primitive).items()})
                self.background.append((primitive,static_background_tangents(primitive)))
        self.groups=base._actor_group_cache or {}
        if not base.actors_enabled:self.groups={}
        self.actor=None
        if self.groups:
            bank=base.bank;indices=[];mapping=[];identities=[]
            for ordinal,(instance,local_ids) in enumerate(self.groups.items()):
                indices.extend(local_ids);mapping.extend([ordinal]*len(local_ids));identities.extend([instance]*len(local_ids))
            idx=torch.tensor(indices,dtype=torch.int64,device=bank.rigid_means_local.device)
            self.local=bank.rigid_means_local[idx].double().to(device)
            self.quaternion=bank.rigid_quats_local[idx].double().to(device)
            self.actor_index=torch.tensor(mapping,dtype=torch.int64,device=device)
            self.actor=GaussianPrimitives(self.local,bank.rigid_scales[idx].to(device),self.quaternion,
                bank.rigid_opacity[idx].to(device),bank.rigid_rgb[idx].to(device),
                torch.tensor(identities,dtype=torch.int64,device=device))
            self.zero=static_background_tangents(self.actor)
        if _compiled_transform is None:
            _compiled_transform=torch.compile(_transform,mode='default',dynamic=True)

    def swept_support_geometry(self,start,end):
        """Mean-motion envelope including rotating rigid actors and opacity fades.

        Camera bounds use the largest Gaussian scale and therefore remain
        valid under an actor's changing covariance orientation. All original
        actor knots inside the band are included; no endpoint-only velocity
        extrapolation is used across a knot or visibility transition.
        """
        import math
        if end<start:raise ValueError('Positive rigid support interval required')
        anchor,_,_,_=self.sample_with_tangent(start)
        counts=sum(len(p.means3d) for p,_ in self.background)
        displacement=torch.zeros(len(anchor.means3d),device=self.device,dtype=torch.float64)
        if self.actor is None:return anchor,displacement
        translation=[];rotation=[]
        for instance in self.groups:
            frozen=getattr(self.base,'freeze_actors_at',None)
            if frozen is not None:
                translation.append(0.);rotation.append(0.);continue
            trajectory=self.base._actor_trajectory_cache[instance]
            stamps=[start]+[float(t) for t in trajectory.times if start<float(t)<end]+[end]
            poses=torch.stack([self.base._actor_pose_tangent(instance,t)[0].cpu().double() for t in stamps])
            R=poses[:,:3,:3]
            def angle(a,b):
                return torch.acos(((torch.diagonal(a@b.transpose(-1,-2),dim1=-2,dim2=-1).sum(-1)-1)*.5).clamp(-1,1))
            theta=min(math.pi,float(angle(R[0],R).max()+angle(R[:-1],R[1:]).max())+1e-7)
            translation.append(float((poses[:,:3,3]-poses[0,:3,3]).norm(dim=-1).max())+1e-7)
            rotation.append(2*math.sin(theta/2))
        values=torch.tensor(list(zip(translation,rotation)),device=self.device,dtype=torch.float64)
        coefficients=values[self.actor_index]
        displacement[counts:]=coefficients[:,0]+coefficients[:,1]*self.local.norm(dim=-1)
        # A faded-out actor may enter later in the band. Its checkpoint
        # opacity, rather than its start-time faded opacity, bounds support.
        opacity=anchor.opacity.clone();opacity[counts:]=self.actor.opacity
        return replace(anchor,opacity=opacity),displacement

    def __getattr__(self,name):return getattr(self.source,name)

    def to_render_device(self,device):
        if str(device)!=self.device:raise ValueError('Cannot change resident scene device')
        return self

    def sample_parts_with_tangent(self,timestamp):
        if getattr(self.source,'start',None) is not None and not self.source.start-1e-9<=timestamp<=self.source.end+1e-9:
            raise ValueError('Scene queried outside its conservative support interval')
        camera,tangent=self.base._camera_at(timestamp)
        parts=list(self.background)
        if self.actor is not None:
            poses=[];derivatives=[];visibility=[]
            for instance in self.groups:
                pose,derivative=self.base._actor_pose_tangent(instance,timestamp)
                poses.append(pose.cpu());derivatives.append(derivative.cpu())
                visibility.append(self.base._actor_visibility_tangent(instance,timestamp))
            T,D=torch.stack(poses),torch.stack(derivatives)
            # Pose interpolation and quaternion conversion retain the existing
            # CPU FP64 convention; only the per-Gaussian transform is fused.
            q=rotmat_to_quat(T[:,:3,:3]);omega=_omega_world_from_dR(D[:,:3,:3],T[:,:3,:3])
            v=torch.tensor(visibility,dtype=torch.float64)
            motions=torch.cat((T[:,:3,:].reshape(len(T),12),D[:,:3,:].reshape(len(T),12),q,omega,v),1)
            # Inductor 2.7 miscompiles quaternion concatenation from a
            # single-row motion table. Padding the tiny table avoids a
            # constexpr index; no Gaussian references the extra row.
            if len(motions)==1:motions=motions.repeat(2,1)
            motions=motions.to(self.device,non_blocking=os.environ.get('EVENTGS_ASYNC_TRANSFERS','0')=='1')
            means,means_dt,quats,quats_dt,opacity,opacity_dt=_compiled_transform(
                self.local,self.quaternion,self.actor.opacity,self.actor_index,motions)
            primitive=replace(self.actor,means3d=means,rotations=quats,opacity=opacity)
            derivatives=GaussianTangents(means_dt,self.zero.scales_dt,quats_dt,opacity_dt,self.zero.sh_coeffs_dt)
            parts.append((primitive,derivatives))
        return parts,camera,tangent

    def sample_with_tangent(self,timestamp):
        from evroot.adapters.actor_trajectory import merge_primitives
        parts,camera,tangent=self.sample_parts_with_tangent(timestamp)
        if not parts:
            primitive,derivative,camera,tangent=self.base.sample_with_tangent(timestamp)
            primitive=replace(primitive,**{k:v.to(self.device) for k,v in vars(primitive).items()})
            derivative=replace(derivative,**{k:v.to(self.device) for k,v in vars(derivative).items()})
            return primitive,derivative,camera,tangent
        primitive,derivative=merge_primitives(parts)
        return primitive,derivative,camera,tangent
