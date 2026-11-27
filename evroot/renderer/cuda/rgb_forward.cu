// Independent primal RGB compositor for numerical baselines. One traversal
// for all three channels; no tangent or event-controller work is performed.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <vector>
#include "transmittance.cuh"
namespace {
template<typename S> __device__ S rgb_exp(S x) {return exp(x);}
template<> __device__ float rgb_exp<float>(float x) {return __expf(x);}
template<typename S> __global__ void rgb_kernel(const S* data,const int64_t* offsets,
    const int* indices,int H,int W,S cutoff,bool smooth,int tail_policy,S tail_epsilon,S* rgb,S* alpha) {
  __shared__ S batch[256][9];
  int tid=threadIdx.x,tile=blockIdx.x,nx=(W+15)/16;
  int x=tile%nx*16+tid%16,y=tile/nx*16+tid/16;
  bool inside=x<W && y<H,done=!inside;
  S T=1,r=0,g=0,b=0;
  for(int64_t base=offsets[tile];base<offsets[tile+1];base+=256) {
    if(__syncthreads_count(!done)==0)break;
    int n=min((int64_t)256,offsets[tile+1]-base);
    if(tid<n) {
      const S* p=data+9LL*indices[base+tid];
      for(int k=0;k<9;++k)batch[tid][k]=p[k];
    }
    __syncthreads();
    if(!done) for(int j=0;j<n;++j) {
      const S* p=batch[j];
      S dx=S(x)+S(.5)-p[0],dy=S(y)+S(.5)-p[1];
      S sigma=S(.5)*(p[2]*dx*dx+p[4]*dy*dy)+p[3]*dx*dy;
      S a=fmin(S(.999),p[8]*rgb_exp(-sigma));
      if(sigma<0 || a<cutoff)continue;
      if(smooth && a<2*cutoff){S q=(a-cutoff)/cutoff;a*=q*q*(3-2*q);}
      S next=T*(1-a);
      if(tail_policy==0 && next<=S(1e-4)){done=true;break;}
      S weight=T*a;
      if(tail_policy==1 && next<2*tail_epsilon)
        weight=tail_transmittance(T,tail_epsilon)-tail_transmittance(next,tail_epsilon);
      r+=weight*p[5];g+=weight*p[6];b+=weight*p[7];T=next;
      if((tail_policy==1 && T<=tail_epsilon) || (tail_policy==2 && T==0)){done=true;break;}
    }
    __syncthreads();
  }
  if(tail_policy==1)T=tail_transmittance(T,tail_epsilon);
  if(inside){int i=y*W+x;rgb[3*i]=r;rgb[3*i+1]=g;rgb[3*i+2]=b;alpha[i]=1-T;}
}
}
std::vector<torch::Tensor> composite_rgb_tiled(torch::Tensor data,torch::Tensor offsets,
    torch::Tensor indices,int64_t H,int64_t W,double cutoff,bool smooth,int64_t tail_policy,double tail_epsilon) {
  TORCH_CHECK(tail_policy>=0 && tail_policy<=2 && tail_epsilon>0 && tail_epsilon<.1,"Invalid transmittance policy");
  TORCH_CHECK(data.is_cuda() && data.is_contiguous() && data.dim()==2 && data.size(1)==9,
      "RGB input must be contiguous CUDA N x 9");
  TORCH_CHECK(offsets.is_cuda() && indices.is_cuda() && offsets.device()==data.device() &&
      indices.device()==data.device() && offsets.scalar_type()==torch::kInt64 &&
      indices.scalar_type()==torch::kInt32 && offsets.is_contiguous() && indices.is_contiguous(),"Invalid RGB index");
  TORCH_CHECK(H>0 && W>0 && offsets.numel()==((H+15)/16)*((W+15)/16)+1,"Invalid RGB sensor grid");
  c10::cuda::CUDAGuard guard(data.device());
  auto rgb=torch::zeros({H,W,3},data.options()),alpha=torch::zeros({H,W},data.options());
  AT_DISPATCH_FLOATING_TYPES(data.scalar_type(),"rgb_forward",[&] {
    rgb_kernel<scalar_t><<<((H+15)/16)*((W+15)/16),256,0,at::cuda::getCurrentCUDAStream()>>>(
        data.data_ptr<scalar_t>(),offsets.data_ptr<int64_t>(),indices.data_ptr<int>(),H,W,cutoff,smooth,tail_policy,tail_epsilon,
        rgb.data_ptr<scalar_t>(),alpha.data_ptr<scalar_t>());
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();return {rgb,alpha};
}
