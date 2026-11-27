// Exact tile candidates, cooperative loading, and sparse tile launches.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <vector>
#include "transmittance.cuh"

namespace {
template<typename S> __device__ S primal_exp(S x) { return exp(x); }
template<> __device__ float primal_exp<float>(float x) { return __expf(x); }
constexpr int BS = 256;
template<typename S> struct Splat { S u,v,ud,vd,a,b,c,ad,bd,cd,y,yd,o,od; int id; };

template<typename S> __global__ void tiled_kernel(const S* packed, const int64_t* ids,
    const int64_t* offsets, const int* candidates, const int64_t* tiles,
    int H, int W, int tile_size, S tau_max, S bg, S alpha_eps, S horizon, bool smooth,
    int tail_policy, S tail_epsilon, bool compute_potential,
    S* Yout, S* Dout, S* Aout, S* ADout, int* Cout,
    int* dominant, int* signature, int* potential) {
  __shared__ Splat<S> shared[BS];
  int tid = threadIdx.x, tile = (int)tiles[blockIdx.x];
  int nx=(W+tile_size-1)/tile_size;
  int px=(tile%nx)*tile_size+tid%tile_size;
  int py=(tile/nx)*tile_size+tid/tile_size;
  bool inside=px<W && py<H && tid<tile_size*tile_size;
  bool done=!inside;
  S T=1.f,Td=0.f,Y=0.f,Yd=0.f,A=0.f,Ad=0.f,best=0.f;
  int count=0, dom=-1, possible=0;
  unsigned int sig=2166136261u;
  int parent_nx=(W+15)/16;
  int parent=((tile/nx)*tile_size/16)*parent_nx+(tile%nx)*tile_size/16;
  int64_t begin=offsets[parent],end=offsets[parent+1];
  for(int64_t base=begin;base<end;base+=BS) {
    if(__syncthreads_count(!done)==0) break;
    int n=(int)min((int64_t)BS,end-base);
    if(tid<n) {
      int i=candidates[base+tid];
      const S* p=packed+14LL*i;
      Splat<S> s={p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7],p[8],p[9],p[10],p[11],p[12],p[13],(int)ids[i]};
      shared[tid]=s;
    }
    __syncthreads();
    if(!done) for(int j=0;j<n;++j) {
      Splat<S> s=shared[j];
      S dx=(float)px+0.5f-s.u,dy=(float)py+0.5f-s.v;
      // First-order motion envelope for probe allocation, never for culling
      // the actual primal/tangent composite. Uncertain covariance stays active.
      if(compute_potential) {
      S delta=horizon*(fabs(s.ad)+2*fabs(s.bd)+fabs(s.cd));
      S aa=s.a-delta,cc=s.c-delta;
      if(aa<=0 || cc<=0 || aa*cc-s.b*s.b<=0) ++possible;
      else {
        S avx=aa*s.ud+s.b*s.vd,avy=s.b*s.ud+cc*s.vd;
        S vv=s.ud*avx+s.vd*avy;
        S shift=vv>1e-20f?fmin(horizon,fmax(-horizon,(dx*avx+dy*avy)/vv)):0.f;
        S ex=dx-shift*s.ud,ey=dy-shift*s.vd;
        S sigma=ex*(aa*ex+s.b*ey)+ey*(s.b*ex+cc*ey);
        S upper=(s.o+horizon*fabs(s.od))*exp(-.5f*fmax(0.f,sigma));
        if(upper>=alpha_eps)++possible;
      }
      }
      S q0=s.a*dx+s.b*dy,q1=s.b*dx+s.c*dy;
      // Match stock gsplat's arithmetic as well as its algebra: at the
      // alpha cutoff a one-ulp difference changes a contributor's membership.
      S sigma=.5f*(s.a*dx*dx+s.c*dy*dy)+s.b*dx*dy;
      S p=-sigma;
      S qd0=s.ad*dx+s.bd*dy,qd1=s.bd*dx+s.cd*dy;
      S pd=-0.5f*(dx*qd0+dy*qd1+2.f*(-s.ud*q0-s.vd*q1));
      S g=primal_exp(p),gd=g*pd;
      S tau=fmin(tau_max,fmax(0.f,s.o*g));
      if(sigma<0.f || tau<alpha_eps) continue;
      S next=T*(1.f-tau);
      S taud=s.od*g+s.o*gd;
      if(tau>=tau_max-1e-12f) taud=0.f;
      if(smooth && tau<2*alpha_eps) {
        S q=(tau-alpha_eps)/alpha_eps;
        S fade=q*q*(3-2*q),slope=6*q*(1-q)/alpha_eps;
        taud*=fade+tau*slope;
        tau*=fade;next=T*(1-tau);
      }
      if(tail_policy==0 && next<=1e-4f) {done=true;break;}
      S w=T*tau,wd=Td*tau+T*taud;
      S nextd=Td*(1.f-tau)-T*taud;
      if(tail_policy==1 && next<2*tail_epsilon) {
        w=tail_transmittance(T,tail_epsilon)-tail_transmittance(next,tail_epsilon);
        wd=tail_derivative(T,tail_epsilon)*Td-tail_derivative(next,tail_epsilon)*nextd;
      }
      Y+=w*s.y;Yd+=wd*s.y+w*s.yd;A+=w;Ad+=wd;
      if(w>1e-8f) ++count;
      if(w>best) {best=w;dom=s.id;}
      // Even a weak depth swap can cross an almost-reached threshold. Include
      // every positive compositing weight; .01 hid real visibility changes.
      // The ordered hash is still a risk cue, not a collision-free certificate.
      if(w>0) sig=(sig^(unsigned int)(s.id+1))*16777619u;
      Td=nextd;T=next;
      if((tail_policy==1 && T<=tail_epsilon) || (tail_policy==2 && T==0)) {done=true;break;}
    }
    __syncthreads();
  }
  if(tail_policy==1) {Td*=tail_derivative(T,tail_epsilon);T=tail_transmittance(T,tail_epsilon);}
  if(inside) {int idx=py*W+px;Yout[idx]=Y+T*bg;Dout[idx]=Yd+Td*bg;
    Aout[idx]=A;ADout[idx]=Ad;Cout[idx]=count;dominant[idx]=dom;signature[idx]=(int)sig;potential[idx]=possible;}
}
}

std::vector<torch::Tensor> composite_tiled(torch::Tensor packed, torch::Tensor ids,
    torch::Tensor offsets, torch::Tensor candidates, torch::Tensor tiles,
    int64_t H,int64_t W,int64_t tile_size,double tau_max,double bg,double alpha_eps,double horizon,bool smooth,
    int64_t tail_policy,double tail_epsilon,bool compute_potential) {
  TORCH_CHECK(tail_policy>=0 && tail_policy<=2 && tail_epsilon>0 && tail_epsilon<.1,"Invalid transmittance policy");
  TORCH_CHECK(packed.is_cuda() && packed.is_contiguous() && (packed.scalar_type()==torch::kFloat32 || packed.scalar_type()==torch::kFloat64),
              "packed must be contiguous CUDA float32 or float64");
  TORCH_CHECK(packed.dim()==2 && packed.size(1)==14,"packed must be N x 14");
  TORCH_CHECK((tile_size==8 || tile_size==16) && H>0 && W>0,
              "tiled kernel requires tile_size in {8,16} and positive shape");
  c10::cuda::CUDAGuard guard(packed.device());
  for(auto t : {ids,offsets,candidates,tiles}) {
    TORCH_CHECK(t.device()==packed.device() && t.is_contiguous(),"index device/contiguity mismatch");
  }
  TORCH_CHECK(ids.scalar_type()==torch::kInt64 && offsets.scalar_type()==torch::kInt64 &&
              tiles.scalar_type()==torch::kInt64 && candidates.scalar_type()==torch::kInt32,"index dtype mismatch");
  auto f=packed.options(), i=f.dtype(torch::kInt32);
  auto Y=torch::zeros({H,W},f),D=torch::zeros_like(Y),A=torch::zeros_like(Y),AD=torch::zeros_like(Y);
  auto C=torch::zeros({H,W},i),dom=torch::full({H,W},-1,i),sig=torch::zeros_like(C),potential=torch::zeros_like(C);
  AT_DISPATCH_FLOATING_TYPES(packed.scalar_type(), "composite_tiled", [&] {
  if(tiles.numel()) tiled_kernel<scalar_t><<<tiles.numel(),BS,0,at::cuda::getCurrentCUDAStream()>>>(
    packed.data_ptr<scalar_t>(),ids.data_ptr<int64_t>(),offsets.data_ptr<int64_t>(),
    candidates.data_ptr<int>(),tiles.data_ptr<int64_t>(),H,W,tile_size,tau_max,bg,alpha_eps,horizon,smooth,tail_policy,tail_epsilon,compute_potential,
    Y.data_ptr<scalar_t>(),D.data_ptr<scalar_t>(),A.data_ptr<scalar_t>(),AD.data_ptr<scalar_t>(),
    C.data_ptr<int>(),dom.data_ptr<int>(),sig.data_ptr<int>(),potential.data_ptr<int>());
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {Y,D,A,AD,C,dom,sig,potential};
}
