// Independent dense-RGB comparator: one thread carries one pixel's FP64
// threshold memory through the sampled video. No Hermite/JVP/controller code.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <vector>

namespace {
template<class S,bool write> __global__ void linear_events_kernel(const S* values,
  const double* times,const double* initial,int64_t pixels,int frames,double cp,double cn,int capacity,
  int64_t* counts,bool* overflow,const int64_t* offsets,int64_t* output_pixel,double* output_time,
  int8_t* output_polarity,double* terminal){
  int64_t pixel=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(pixel>=pixels)return;
  double reference=initial[pixel];int64_t count=0;
  for(int frame=0;frame<frames-1;++frame){
    double a=double(values[int64_t(frame)*pixels+pixel]),b=double(values[int64_t(frame+1)*pixels+pixel]);
    double delta=b-a,cursor=0;int emitted=0;
    if(fabs(delta)<=1e-12)continue;
    int polarity=delta>0?1:-1;double threshold=polarity>0?cp:-cn;
    while(true){
      double alpha=(reference+threshold-a)/delta;
      if(!(alpha>cursor+1e-15&&alpha<=1.+1e-12&&isfinite(alpha)))break;
      if(emitted==capacity){if(!write)overflow[pixel]=true;return;}
      double clipped=fmin(1.,fmax(0.,alpha));
      if(write){int64_t index=offsets[pixel]+count;output_pixel[index]=pixel;
        output_time[index]=times[frame]+clipped*(times[frame+1]-times[frame]);output_polarity[index]=polarity;}
      reference+=threshold;cursor=clipped;++count;++emitted;
    }
  }
  if(!write){counts[pixel]=count;terminal[pixel]=reference;}
}
}

std::vector<torch::Tensor> dense_linear_events_cuda(torch::Tensor values,torch::Tensor times,
  torch::Tensor initial,double cp,double cn,int64_t capacity,int64_t max_total){
  TORCH_CHECK(values.is_cuda()&&values.is_contiguous()&&values.dim()==3&&values.size(0)>=2,
    "Expected contiguous CUDA [T,H,W] log signals");
  TORCH_CHECK(values.scalar_type()==torch::kFloat32||values.scalar_type()==torch::kFloat64,"Expected floating log signals");
  TORCH_CHECK(times.is_cuda()&&times.device()==values.device()&&times.is_contiguous()&&
    times.scalar_type()==torch::kFloat64&&times.numel()==values.size(0),"Invalid dense timestamps");
  int64_t pixels=values.size(1)*values.size(2);int frames=values.size(0);
  TORCH_CHECK(initial.is_cuda()&&initial.device()==values.device()&&initial.is_contiguous()&&
    initial.scalar_type()==torch::kFloat64&&initial.numel()==pixels,"Invalid FP64 threshold initialization");
  TORCH_CHECK(cp>0&&cn>0&&capacity>0&&max_total>0,"Positive dense comparator settings required");
  c10::cuda::CUDAGuard guard(values.device());
  auto integer=values.options().dtype(torch::kInt64),floating=values.options().dtype(torch::kFloat64);
  auto counts=torch::zeros({pixels},integer),overflow=torch::zeros({pixels},values.options().dtype(torch::kBool));
  auto terminal=torch::empty({pixels},floating);
  AT_DISPATCH_FLOATING_TYPES(values.scalar_type(),"dense_linear_count",[&]{
    if(pixels)linear_events_kernel<scalar_t,false><<<(pixels+127)/128,128,0,c10::cuda::getCurrentCUDAStream()>>>(
      values.data_ptr<scalar_t>(),times.data_ptr<double>(),initial.data_ptr<double>(),pixels,frames,cp,cn,capacity,
      counts.data_ptr<int64_t>(),overflow.data_ptr<bool>(),nullptr,nullptr,nullptr,nullptr,terminal.data_ptr<double>());
  });C10_CUDA_KERNEL_LAUNCH_CHECK();
  TORCH_CHECK(!overflow.any().item<bool>(),"Dense RGB comparator exceeded per-interval pixel capacity");
  auto offsets=torch::cat({torch::zeros({1},integer),counts.cumsum(0)});
  int64_t total=offsets[-1].item<int64_t>();
  TORCH_CHECK(total<=max_total,"Dense RGB comparator exceeded explicit total event capacity");
  auto pixel=torch::empty({total},integer),stamp=torch::empty({total},floating);
  auto polarity=torch::empty({total},values.options().dtype(torch::kInt8));
  AT_DISPATCH_FLOATING_TYPES(values.scalar_type(),"dense_linear_write",[&]{
    if(pixels)linear_events_kernel<scalar_t,true><<<(pixels+127)/128,128,0,c10::cuda::getCurrentCUDAStream()>>>(
      values.data_ptr<scalar_t>(),times.data_ptr<double>(),initial.data_ptr<double>(),pixels,frames,cp,cn,capacity,
      nullptr,nullptr,offsets.data_ptr<int64_t>(),pixel.data_ptr<int64_t>(),stamp.data_ptr<double>(),
      polarity.data_ptr<int8_t>(),nullptr);
  });C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {pixel,stamp,polarity,terminal.reshape({values.size(1),values.size(2)})};
}
