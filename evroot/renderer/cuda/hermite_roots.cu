// Two-pass per-pixel solver. Capacity never silently drops a threshold crossing.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <vector>

namespace {
struct Curve {
  double a,ad,b,bd,h;
  __device__ double value(double s) const {
    double s2=s*s,s3=s2*s;
    return (2*s3-3*s2+1)*a+(s3-2*s2+s)*(h*ad)+(-2*s3+3*s2)*b+(s3-s2)*(h*bd);
  }
  __device__ double deriv(double s) const {
    return (6*s*s-6*s)*a+(3*s*s-4*s+1)*(h*ad)+(-6*s*s+6*s)*b+(3*s*s-2*s)*(h*bd);
  }
};
__device__ bool monotone_half(double a,double ad,double b,double bd,double h) {
  double slope=(b-a)/h;
  if(slope==0.)return ad==0.&&bd==0.;
  double alpha=ad/slope,beta=bd/slope;
  return alpha>=0.&&beta>=0.&&alpha*alpha+beta*beta<=9.;
}
__device__ int breaks_for(Curve c,double* br) {
  double A=6*(c.a-c.b)+3*c.h*(c.ad+c.bd),B=-6*(c.a-c.b)-4*c.h*c.ad-2*c.h*c.bd,C=c.h*c.ad;
  int n=1;br[0]=0;
  if(fabs(A)<1e-14) {
    if(fabs(B)>1e-14) {double r=-C/B;if(r>0 && r<1) br[n++]=r;}
  } else {
    double disc=B*B-4*A*C;
    if(disc>=0) {
      double sd=sqrt(disc),r1=(-B-sd)/(2*A),r2=(-B+sd)/(2*A);
      if(r1>r2) {double tmp=r1;r1=r2;r2=tmp;}
      if(r1>0 && r1<1) br[n++]=r1;
      if(r2>0 && r2<1 && (n==1 || fabs(r2-br[n-1])>1e-10)) br[n++]=r2;
    }
  }
  br[n++]=1;return n;
}
__device__ double crossing(Curve c,double target,bool up,double after,double tol,const double* br,int n) {
  for(int j=0;j<n-1;++j) {
    double lo=br[j],hi=br[j+1];bool inc=j==n-2;
    if(hi-lo<=1e-18 || hi<=after+1e-15) continue;
    double a=c.value(lo),b=c.value(hi),s=-1;
    if(inc && fabs(b-target)<=tol && (up ? a<target+tol : a>target-tol)) s=hi;
    else {
      if(up ? !(a<target-tol && b>=target-tol) : !(a>target+tol && b<=target+tol)) continue;
      double l=lo,r=hi;
      for(int k=0;k<60;++k) {
        double mid=.5*(l+r),f=c.value(mid)-target;
        // A signal residual alone gives no timing accuracy on a flat slope.
        // Stop at an exact root or a sufficiently narrow TIME bracket.
        if(f==0.) {s=mid;break;}
        if(up ? f<0 : f>0) l=mid; else r=mid;
        s=r;
        if((r-l)*c.h<=1e-11) {s=inc?r:.5*(l+r);break;}
      }
      if(s<=lo+1e-15 || (!inc && s>=hi-1e-15)) continue;
      if(inc) s=fmin(s,hi);
      double d=c.deriv(s);
      if(up ? d< -1e-9 : d>1e-9) continue;
    }
    if(s>after+1e-15) return s;
  }
  return -1;
}

// A cursor emits one threshold crossing at a time. The embedded solver walks
// the coarse cubic and the two fine cubics together, comparing EVERY ordinal
// crossing without staging three event lists or synchronizing three times.
struct Crossing {double time;int polarity;};
struct Cursor {
  Curve c;double t0,cp,cn,ref,prev,br[4],residual;
  int cap,num=0,anchors=0,nb;bool anchor,overflow=false;
  __device__ Cursor(Curve curve,double start,double positive,double negative,
      double reference,double last,int capacity,bool reconcile):
      c(curve),t0(start),cp(positive),cn(negative),ref(reference),prev(last),
      cap(capacity),anchor(reconcile) {
    nb=breaks_for(c,br);residual=c.a-ref;
  }
  __device__ bool next(Crossing& event) {
    if(anchor && (residual>=cp || residual<=-cn)) {
      if(num>=cap){overflow=true;return false;}
      int p=residual>=cp?1:-1;double step=p>0?cp:-cn;
      event={t0+anchors*1e-12,p};ref+=step;residual-=step;
      prev=event.time;++num;++anchors;return true;
    }
    double after=fmax(0.,(prev-t0)/c.h);
    double pos=crossing(c,ref+cp,true,after,1e-12,br,nb);
    double neg=crossing(c,ref-cn,false,after,1e-12,br,nb);
    if(pos<0 && neg<0)return false;
    if(num>=cap){overflow=true;return false;}
    int p=(pos>=0 && (neg<0 || pos<=neg))?1:-1;
    double s=p>0?pos:neg,time=t0+s*c.h;
    if(fabs(time-prev)<=1e-18)time=prev+1e-12;
    event={time,p};ref+=p>0?cp:-cn;prev=time;++num;return true;
  }
};

template<bool WRITE>
__global__ void embedded_kernel(const double* input,int N,double t0,double t1,double cp,double cn,
    int cap,const int64_t* offsets,int* counts,int* anchor_counts,bool* overflows,
    double* refs,double* lasts,double* errors,int* pixels,double* times,int8_t* polarities) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=N)return;
  double h=t1-t0,mid=(t0+t1)*.5;
  double a=input[i],ad=input[N+i],m=input[2*N+i],md=input[3*N+i],
      b=input[4*N+i],bd=input[5*N+i],ref=input[6*N+i],last=input[7*N+i];
  Cursor coarse({a,ad,b,bd,h},t0,cp,cn,ref,last,cap,true);
  Cursor fine({a,ad,m,md,mid-t0},t0,cp,cn,ref,last,cap,true);
  bool second=false,fine_overflow=false;int count=0,anchors=0;
  double error=0;int64_t start=WRITE?offsets[i]:0;
  while(true) {
    Crossing ce,fe;bool hc=coarse.next(ce),hf=fine.next(fe);
    if(!hf && !second) {
      fine_overflow=fine.overflow;anchors+=fine.anchors;
      fine=Cursor({m,md,b,bd,t1-mid},mid,cp,cn,fine.ref,fine.prev,cap,true);
      second=true;hf=fine.next(fe);
    }
    if(hf) {
      if(WRITE){pixels[start+count]=i;times[start+count]=fe.time;polarities[start+count]=fe.polarity;}
      ++count;
    }
    if(hc!=hf || (hc && ce.polarity!=fe.polarity))error=INFINITY;
    else if(hc)error=fmax(error,fabs(ce.time-fe.time));
    if(!hc && !hf)break;
  }
  if(!WRITE) {
    counts[i]=count;anchor_counts[i]=anchors+fine.anchors;
    overflows[i]=coarse.overflow||fine_overflow||fine.overflow;
    refs[i]=fine.ref;lasts[i]=fine.prev;errors[i]=error;
  }
}

template<bool WRITE>
__global__ void roots_kernel(const double* input,int N,double t0,double t1,double cp,double cn,
    int cap,bool anchor,bool float_reference,const int64_t* offsets,
    int* counts,int* anchors,bool* overflow,bool* risks,double* refs,double* lasts,
    int* pixels,double* times,int8_t* polarities) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=N)return;
  Curve c={input[i],input[N+i],input[2*N+i],input[3*N+i],t1-t0};
  double ref=input[4*N+i],prev=input[5*N+i],tol=float_reference?fmax(1e-6,1e-5*fmax(cp,cn)):1e-12;
  int num=0,nanchor=0;
  int64_t start=WRITE?offsets[i]:0;
  double acp=float_reference?(double)(float)cp:cp,acn=float_reference?(double)(float)cn:cn;
  double residual=c.a-ref;
  if(float_reference) residual=(float)residual;
  if(anchor) while(num<cap && (residual>=acp || residual<=-acn)) {
    int pol=residual>=acp?1:-1;double step=pol>0?acp:-acn;
    double ts=t0+nanchor*1e-12;
    if(WRITE) {pixels[start+num]=i;times[start+num]=ts;polarities[start+num]=pol;}
    ref+=step;residual-=step;
    if(float_reference) {ref=(float)ref;residual=(float)residual;}
    prev=ts;++num;++nanchor;
  }
  double br[4];int nb=breaks_for(c,br);
  double low=fmin(c.a,c.b),high=fmax(c.a,c.b);
  for(int j=1;j<nb-1;++j) {double v=c.value(br[j]);low=fmin(low,v);high=fmax(high,v);}
  bool risk=high>=ref+cp-tol || low<=ref-cn+tol;
  bool extra=false;
  if(risk) while(true) {
    double after=fmax(0.,(prev-t0)/c.h);
    double pos=crossing(c,ref+cp,true,after,tol,br,nb);
    double neg=crossing(c,ref-cn,false,after,tol,br,nb);
    if(pos<0 && neg<0)break;
    if(num>=cap){extra=true;break;}
    int pol=(pos>=0 && (neg<0 || pos<=neg))?1:-1;
    double s=pol>0?pos:neg,ts=t0+s*c.h;
    if(fabs(ts-prev)<=1e-18)ts=prev+1e-12;
    if(WRITE) {pixels[start+num]=i;times[start+num]=ts;polarities[start+num]=pol;}
    ref+=pol>0?cp:-cn;prev=ts;++num;
  }
  if(anchor && nanchor==cap && (residual>=acp || residual<=-acn)) extra=true;
  if(!WRITE) {counts[i]=num;anchors[i]=nanchor;overflow[i]=extra;risks[i]=risk;
              refs[i]=ref;lasts[i]=prev;}
}

// Same Cursor/root semantics as embedded_kernel. Acceptance, masked state
// commit and split compaction share one host packet instead of many per-mask
// nonzero/reduction synchronizations. Rejected trial events are never emitted.
template<bool WRITE>
__global__ void controlled_kernel(const double* input,const bool* flags,int N,double t0,double t1,
    double cp,double cn,int cap,double safety,double tolerance,const int64_t* event_offsets,
    const int64_t* split_offsets,int* counts,int* splits,double* refs,double* lasts,double* errors,
    double* statistics,int* pixels,double* times,int8_t* polarities,int64_t* split_ids) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=N)return;
  if(WRITE && splits[i]){split_ids[split_offsets[i]]=i;return;}
  double h=t1-t0,mid=(t0+t1)*.5;
  double a=input[i],ad=input[N+i],m=input[2*N+i],md=input[3*N+i],b=input[4*N+i],bd=input[5*N+i];
  double reference=input[6*N+i],previous=input[7*N+i];
  Cursor coarse({a,ad,b,bd,h},t0,cp,cn,reference,previous,cap,true);
  Cursor fine({a,ad,m,md,mid-t0},t0,cp,cn,reference,previous,cap,true);
  bool second=false,fine_overflow=false;int count=0,anchors=0;double error=0;
  int64_t start=WRITE?event_offsets[i]:0;
  while(true) {
    Crossing ce,fe;bool hc=coarse.next(ce),hf=fine.next(fe);
    if(!hf && !second) {
      fine_overflow=fine.overflow;anchors+=fine.anchors;
      fine=Cursor({m,md,b,bd,t1-mid},mid,cp,cn,fine.ref,fine.prev,cap,true);
      second=true;hf=fine.next(fe);
    }
    if(hf){if(WRITE){pixels[start+count]=i;times[start+count]=fe.time;polarities[start+count]=fe.polarity;}++count;}
    if(hc!=hf || (hc && ce.polarity!=fe.polarity))error=INFINITY;
    else if(hc)error=fmax(error,fabs(ce.time-fe.time));
    if(!hc && !hf)break;
  }
  if(!WRITE) {
    bool timed=safety*error>tolerance;
    bool zero_ambiguous=false;
    double uncertainty=input[8*N+i];
    if(count==0 && uncertainty>=0.) {
      // Match hermite_value_bounds, including its near-linear convention.
      // This bounds the interpolant, not an arbitrary unsampled signal.
      Curve c={a,ad,b,bd,h};double low=fmin(a,b),high=fmax(a,b);
      double A=6*(a-b)+3*h*(ad+bd),B=-6*(a-b)-4*h*ad-2*h*bd,C=h*ad;
      double disc=B*B-4*A*C;
      if(disc>=0.) {
        double roots[2]={NAN,NAN};
        if(fabs(A)<1e-12) {if(fabs(B)>1e-12)roots[0]=-C/B;}
        else {double sd=sqrt(disc);roots[0]=(-B-sd)/(2*A);roots[1]=(-B+sd)/(2*A);}
        for(int j=0;j<2;++j)if(isfinite(roots[j]) && roots[j]>0. && roots[j]<1.) {
          double v=c.value(roots[j]);low=fmin(low,v);high=fmax(high,v);
        }
      }
      double clearance=fmax(0.,fmin(reference+cp-high,low-(reference-cn)));
      zero_ambiguous=uncertainty>clearance+2e-6;
      if(h<=input[9*N+i]) {
        // Same empirical small-bracket safeguard as the Python controller:
        // a subthreshold step moving away must not refine forever.
        double motion=h/4*fmax(fmax(fabs(ad),fabs(md)),fabs(bd));
        bool possible=fmax(fmax(a,m),b)+motion>=reference+cp-2e-6 ||
            fmin(fmin(a,m),b)-motion<=reference-cn+2e-6;
        bool monotone=monotone_half(a,ad,m,md,h/2)&&monotone_half(m,md,b,bd,h/2)&&(m-a)*(b-m)>=0.;
        zero_ambiguous=zero_ambiguous&&possible&&!monotone;
      }
    }
    bool split=timed||flags[i]||flags[N+i]||coarse.overflow||fine_overflow||fine.overflow||zero_ambiguous;
    counts[i]=split?0:count;splits[i]=split;
    refs[i]=split?reference:fine.ref;lasts[i]=split?previous:fine.prev;errors[i]=error;
    atomicAdd(statistics,split?0.:double(count));
    atomicAdd(statistics+1,split?1.:0.);atomicAdd(statistics+2,split?0.:1.);
    atomicAdd(statistics+3,split&&timed?1.:0.);
    atomicAdd(statistics+4,split&&flags[2*N+i]?1.:0.);
    atomicAdd(statistics+5,split&&flags[i]?1.:0.);
    atomicAdd(statistics+6,double(anchors+fine.anchors));
    if(!split)atomicMax(reinterpret_cast<unsigned long long*>(statistics+7),__double_as_longlong(error));
    atomicAdd(statistics+8,split&&zero_ambiguous?1.:0.);
  }
}
}

std::vector<torch::Tensor> solve_hermite_cuda(torch::Tensor input,double t0,double t1,
    double cp,double cn,int64_t cap,bool anchor,bool float_reference) {
  TORCH_CHECK(input.is_cuda() && input.is_contiguous() && input.scalar_type()==torch::kFloat64,
              "Hermite input must be contiguous CUDA float64");
  TORCH_CHECK(input.dim()==2 && input.size(0)==6 && t1>t0 && cp>0 && cn>0 && cap>0,
              "invalid Hermite shape, interval, threshold or capacity");
  c10::cuda::CUDAGuard guard(input.device());
  int N=input.size(1);auto f=input.options(),i=f.dtype(torch::kInt32),b=f.dtype(torch::kBool);
  auto count=torch::zeros({N},i),anchors=torch::zeros_like(count);
  auto overflow=torch::zeros({N},b),risk=torch::zeros_like(overflow);
  auto ref=torch::empty({N},f),last=torch::empty_like(ref);
  auto stream=at::cuda::getCurrentCUDAStream();
  if(N) roots_kernel<false><<<(N+255)/256,256,0,stream>>>(input.data_ptr<double>(),N,t0,t1,cp,cn,
      cap,anchor,float_reference,nullptr,count.data_ptr<int>(),anchors.data_ptr<int>(),
      overflow.data_ptr<bool>(),risk.data_ptr<bool>(),ref.data_ptr<double>(),last.data_ptr<double>(),nullptr,nullptr,nullptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  auto ends=count.to(torch::kInt64).cumsum(0),starts=ends-count;
  int64_t total=N?ends[-1].item<int64_t>():0;
  auto pixels=torch::empty({total},i),times=torch::empty({total},f),pol=torch::empty({total},f.dtype(torch::kInt8));
  if(total) roots_kernel<true><<<(N+255)/256,256,0,stream>>>(input.data_ptr<double>(),N,t0,t1,cp,cn,
      cap,anchor,float_reference,starts.data_ptr<int64_t>(),count.data_ptr<int>(),anchors.data_ptr<int>(),
      overflow.data_ptr<bool>(),risk.data_ptr<bool>(),ref.data_ptr<double>(),last.data_ptr<double>(),
      pixels.data_ptr<int>(),times.data_ptr<double>(),pol.data_ptr<int8_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {pixels,times,pol,ref,last,count,anchors,overflow,risk};
}

std::vector<torch::Tensor> solve_embedded_hermite_cuda(torch::Tensor input,double t0,double t1,
    double cp,double cn,int64_t cap) {
  TORCH_CHECK(input.is_cuda() && input.is_contiguous() && input.scalar_type()==torch::kFloat64 &&
      input.dim()==2 && input.size(0)==8 && t1>t0 && cp>0 && cn>0 && cap>0,
      "Embedded Hermite requires contiguous CUDA float64 [8,N] and valid thresholds/interval/capacity");
  c10::cuda::CUDAGuard guard(input.device());
  int N=input.size(1);auto f=input.options(),i=f.dtype(torch::kInt32);
  auto count=torch::zeros({N},i),anchors=torch::zeros_like(count);
  auto overflow=torch::zeros({N},f.dtype(torch::kBool));
  auto ref=torch::empty({N},f),last=torch::empty_like(ref),error=torch::empty_like(ref);
  auto stream=at::cuda::getCurrentCUDAStream();
  if(N)embedded_kernel<false><<<(N+255)/256,256,0,stream>>>(input.data_ptr<double>(),N,t0,t1,cp,cn,
      cap,nullptr,count.data_ptr<int>(),anchors.data_ptr<int>(),overflow.data_ptr<bool>(),
      ref.data_ptr<double>(),last.data_ptr<double>(),error.data_ptr<double>(),nullptr,nullptr,nullptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  auto ends=count.to(torch::kInt64).cumsum(0),starts=ends-count;
  int64_t total=N?ends[-1].item<int64_t>():0;
  auto pixels=torch::empty({total},i),times=torch::empty({total},f),pol=torch::empty({total},f.dtype(torch::kInt8));
  if(total)embedded_kernel<true><<<(N+255)/256,256,0,stream>>>(input.data_ptr<double>(),N,t0,t1,cp,cn,
      cap,starts.data_ptr<int64_t>(),count.data_ptr<int>(),anchors.data_ptr<int>(),overflow.data_ptr<bool>(),
      ref.data_ptr<double>(),last.data_ptr<double>(),error.data_ptr<double>(),pixels.data_ptr<int>(),
      times.data_ptr<double>(),pol.data_ptr<int8_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {pixels,times,pol,ref,last,count,anchors,overflow,error};
}

std::vector<torch::Tensor> control_embedded_hermite_cuda(torch::Tensor input,torch::Tensor flags,
    double t0,double t1,double cp,double cn,int64_t cap,double safety,double tolerance) {
  TORCH_CHECK(input.is_cuda() && input.is_contiguous() && input.scalar_type()==torch::kFloat64 &&
      input.dim()==2 && input.size(0)==10 && t1>t0 && cp>0 && cn>0 && cap>0 && safety>=1 && tolerance>0,
      "Controlled Hermite requires CUDA float64 [10,N] and valid solver settings");
  TORCH_CHECK(flags.device()==input.device() && flags.is_contiguous() && flags.scalar_type()==torch::kBool &&
      flags.dim()==2 && flags.size(0)==3 && flags.size(1)==input.size(1),"Expected alias/visibility defect/visibility [3,N]");
  c10::cuda::CUDAGuard guard(input.device());
  int N=input.size(1);auto f=input.options(),i=f.dtype(torch::kInt32),l=f.dtype(torch::kInt64);
  auto counts=torch::zeros({N},i),splits=torch::zeros_like(counts);
  auto ref=torch::empty({N},f),last=torch::empty_like(ref),error=torch::empty_like(ref);
  auto statistics=torch::zeros({9},f);auto stream=at::cuda::getCurrentCUDAStream();
  if(N)controlled_kernel<false><<<(N+255)/256,256,0,stream>>>(input.data_ptr<double>(),flags.data_ptr<bool>(),N,
      t0,t1,cp,cn,cap,safety,tolerance,nullptr,nullptr,counts.data_ptr<int>(),splits.data_ptr<int>(),
      ref.data_ptr<double>(),last.data_ptr<double>(),error.data_ptr<double>(),statistics.data_ptr<double>(),nullptr,nullptr,nullptr,nullptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  auto event_ends=counts.to(torch::kInt64).cumsum(0),event_starts=event_ends-counts;
  auto split_ends=splits.to(torch::kInt64).cumsum(0),split_starts=split_ends-splits;
  // The only host observation combines allocation sizes and all acceptance
  // bookkeeping. Decisions themselves have already been made per pixel.
  auto host=statistics.to(torch::kCPU);const double* packet=host.data_ptr<double>();
  int64_t total=static_cast<int64_t>(packet[0]),n_split=static_cast<int64_t>(packet[1]);
  auto pixels=torch::empty({total},i),times=torch::empty({total},f),pol=torch::empty({total},f.dtype(torch::kInt8));
  auto split_ids=torch::empty({n_split},l);
  if(N)controlled_kernel<true><<<(N+255)/256,256,0,stream>>>(input.data_ptr<double>(),flags.data_ptr<bool>(),N,
      t0,t1,cp,cn,cap,safety,tolerance,event_starts.data_ptr<int64_t>(),split_starts.data_ptr<int64_t>(),
      counts.data_ptr<int>(),splits.data_ptr<int>(),ref.data_ptr<double>(),last.data_ptr<double>(),error.data_ptr<double>(),
      statistics.data_ptr<double>(),pixels.data_ptr<int>(),times.data_ptr<double>(),pol.data_ptr<int8_t>(),split_ids.data_ptr<int64_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {pixels,times,pol,ref,last,split_ids,error,host};
}
