// Exact per-Gaussian projection and analytic JVP in one launch. The independent
// RGB path uses the derivative-free specialization of the SAME signal model.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <vector>
#include <cmath>
#include <type_traits>

namespace {
template<class S,bool J> struct Dual {
  S v,d;
  __device__ Dual(S value=0,S derivative=0):v(value),d(J?derivative:S(0)){}
  __device__ Dual operator+(Dual b)const{return {v+b.v,J?d+b.d:S(0)};}
  __device__ Dual operator-(Dual b)const{return {v-b.v,J?d-b.d:S(0)};}
  __device__ Dual operator-()const{return {-v,J?-d:S(0)};}
  __device__ Dual operator*(Dual b)const{return {v*b.v,J?d*b.v+v*b.d:S(0)};}
  __device__ Dual operator/(Dual b)const{return {v/b.v,J?(d*b.v-v*b.d)/(b.v*b.v):S(0)};}
};
template<class S,bool J> __device__ Dual<S,J> root(Dual<S,J> a){S r=sqrt(a.v);return {r,J?a.d/(S(2)*r):S(0)};}
template<class S,bool J> __device__ Dual<S,J> clamp(Dual<S,J> a,S lo,S hi){
  return {fmin(hi,fmax(lo,a.v)),a.v>lo&&a.v<hi?a.d:S(0)};
}
template<int N,class D> __device__ void normalized(D* a,typename std::remove_reference<decltype(a[0].v)>::type eps){
  using S=decltype(a[0].v);S square=0,dot=0;
  for(int k=0;k<N;++k)square+=a[k].v*a[k].v;
  S n=fmax(sqrt(square),eps);
  for(int k=0;k<N;++k){a[k].v/=n;dot+=a[k].v*a[k].d;}
  for(int k=0;k<N;++k)a[k].d=(a[k].d-a[k].v*dot)/n;
}
template<class D> __device__ void product3(const D* a,const D* b,D* c){
  for(int i=0;i<3;++i)for(int j=0;j<3;++j){
    D value(0);for(int k=0;k<3;++k)value=value+a[3*i+k]*b[3*k+j];c[3*i+j]=value;
  }
}
template<class D> __device__ void transpose3(const D* a,D* b){
  for(int i=0;i<3;++i)for(int j=0;j<3;++j)b[3*i+j]=a[3*j+i];
}
template<class D> __device__ void inverse3(const D* a,D* b){
  b[0]=a[4]*a[8]-a[5]*a[7];b[1]=a[2]*a[7]-a[1]*a[8];b[2]=a[1]*a[5]-a[2]*a[4];
  b[3]=a[5]*a[6]-a[3]*a[8];b[4]=a[0]*a[8]-a[2]*a[6];b[5]=a[2]*a[3]-a[0]*a[5];
  b[6]=a[3]*a[7]-a[4]*a[6];b[7]=a[1]*a[6]-a[0]*a[7];b[8]=a[0]*a[4]-a[1]*a[3];
  D determinant=a[0]*b[0]+a[1]*b[3]+a[2]*b[6];
  for(int k=0;k<9;++k)b[k]=b[k]/determinant;
}

template<class S,bool J> __global__ void projection_kernel(
  const S* means,const S* scales,const S* quats,const S* opacity,const S* sh,
  const S* means_d,const S* scales_d,const S* quats_d,const S* opacity_d,const S* sh_d,
  const S* view,const S* view_d,const S* K,int N,int coefficients,int H,int W,
  int native_H,int native_W,int ox,int oy,S near,S far,S eps2d,S radius_factor,
  S* output,bool* valid_output,int* parent_bounds){
  int n=blockIdx.x*blockDim.x+threadIdx.x;if(n>=N)return;
  using D=Dual<S,J>;
  D q[4];for(int k=0;k<4;++k)q[k]=D(quats[4LL*n+k],J?quats_d[4LL*n+k]:S(0));
  normalized<4>(q,S(1e-12));
  D w=q[0],x=q[1],y=q[2],z=q[3],two(S(2));
  D Rg[9]={w*w+x*x-y*y-z*z,two*(x*y-w*z),two*(x*z+w*y),
    two*(x*y+w*z),w*w-x*x+y*y-z*z,two*(y*z-w*x),
    two*(x*z-w*y),two*(y*z+w*x),w*w-x*x-y*y+z*z};
  D cov_world[9];
  for(int i=0;i<3;++i)for(int j=0;j<3;++j){
    D sum(0);for(int k=0;k<3;++k){D s(scales[3LL*n+k],J?scales_d[3LL*n+k]:S(0));
      sum=sum+Rg[3*i+k]*(s*s)*Rg[3*j+k];}cov_world[3*i+j]=sum;
  }
  D Rc[9],translation[3],position[3],world[3];
  for(int i=0;i<3;++i){
    translation[i]=D(view[4*i+3],J?view_d[4*i+3]:S(0));
    world[i]=D(means[3LL*n+i],J?means_d[3LL*n+i]:S(0));
    for(int j=0;j<3;++j)Rc[3*i+j]=D(view[4*i+j],J?view_d[4*i+j]:S(0));
  }
  for(int i=0;i<3;++i){position[i]=translation[i];for(int k=0;k<3;++k)position[i]=position[i]+Rc[3*i+k]*world[k];}
  D X=position[0],Y=position[1],Z=position[2];
  S fx=K[0],fy=K[4],cx=K[2]+S(ox),cy=K[5]+S(oy);
  D u=D(fx)*X/Z+D(cx)-D(S(ox)),v=D(fy)*Y/Z+D(cy)-D(S(oy));
  // Preserve the reference quotient's derivative operation ordering.
  u.d=J?fx*(X.d*Z.v-X.v*Z.d)/(Z.v*Z.v):S(0);
  v.d=J?fy*(Y.d*Z.v-Y.v*Z.d)/(Z.v*Z.v):S(0);
  S lx0=cx/fx+S(.15)*S(native_W)/fx,lx1=(S(native_W)-cx)/fx+S(.15)*S(native_W)/fx;
  S ly0=cy/fy+S(.15)*S(native_H)/fy,ly1=(S(native_H)-cy)/fy+S(.15)*S(native_H)/fy;
  D tx=Z*clamp(X/Z,-lx0,lx1),ty=Z*clamp(Y/Z,-ly0,ly1),zero(S(0));
  D jacobian[6]={D(fx)/Z,zero,-D(fx)*tx/(Z*Z),zero,D(fy)/Z,-D(fy)*ty/(Z*Z)};
  D temp[9],transpose[9],cov_camera[9];
  product3(Rc,cov_world,temp);transpose3(Rc,transpose);product3(temp,transpose,cov_camera);
  D cov[4];
  for(int i=0;i<2;++i)for(int j=0;j<2;++j){D sum(0);
    for(int k=0;k<3;++k){D inner(0);for(int l=0;l<3;++l)inner=inner+jacobian[3*i+l]*cov_camera[3*l+k];
      sum=sum+inner*jacobian[3*j+k];}cov[2*i+j]=sum+D(i==j?eps2d:S(0));
  }
  S determinant=fmax(cov[0].v*cov[3].v-cov[1].v*cov[2].v,S(1e-10));
  S Q[4]={cov[3].v/determinant,-cov[1].v/determinant,-cov[1].v/determinant,cov[0].v/determinant},Qd[4];
  for(int i=0;i<2;++i)for(int j=0;j<2;++j){S sum=0;
    for(int k=0;k<2;++k){S inner=0;for(int l=0;l<2;++l)inner-=Q[2*i+l]*cov[2*l+k].d;
      sum+=inner*Q[2*k+j];}Qd[2*i+j]=J?sum:S(0);
  }
  S half=(cov[0].v+cov[3].v)*S(.5);
  S eigen=half+sqrt(fmax(half*half-determinant,S(.01)));
  S radius=ceil(radius_factor*sqrt(eigen));
  bool valid=determinant>S(0)&&Z.v>near&&Z.v<far;
  if(!valid)radius=0;
  bool inside=u.v+radius>S(0)&&u.v-radius<S(W)&&v.v+radius>S(0)&&v.v-radius<S(H);
  if(!inside)radius=0;valid=valid&&radius>S(0);
  D inverse[9],direction[3];inverse3(Rc,inverse);
  for(int i=0;i<3;++i){D center(0);for(int k=0;k<3;++k)center=center-inverse[3*i+k]*translation[k];direction[i]=world[i]-center;}
  normalized<3>(direction,S(1e-8));x=direction[0];y=direction[1];z=direction[2];
  D basis[16];basis[0]=D(S(.28209479177387814));
  basis[1]=-D(S(.48860251190292))*y;basis[2]=D(S(.48860251190292))*z;basis[3]=-D(S(.48860251190292))*x;
  D z2=z*z,fc1=x*x-y*y,fs1=D(S(2))*x*y;
  if(coefficients>=9){
    basis[4]=D(S(.5462742152960395))*fs1;basis[5]=-D(S(1.092548430592079))*z*y;
    basis[6]=D(S(.9461746957575601))*z2-D(S(.3153915652525201));
    basis[7]=-D(S(1.092548430592079))*z*x;basis[8]=D(S(.5462742152960395))*fc1;
  }
  if(coefficients>=16){
    D f0=-D(S(2.285228997322329))*z2+D(S(.4570457994644658)),f1=D(S(1.445305721320277))*z;
    basis[9]=-D(S(.5900435899266435))*(x*fs1+y*fc1);basis[10]=f1*fs1;basis[11]=f0*y;
    basis[12]=z*(D(S(1.865881662950577))*z2-D(S(1.119528997770346)));
    basis[13]=f0*x;basis[14]=f1*fc1;basis[15]=-D(S(.5900435899266435))*(x*fc1-y*fs1);
  }
  D colors[3];
  for(int c=0;c<3;++c){D sum(S(.5));
    if(coefficients==1){sum=D(sh[3LL*n+c],J?sh_d[3LL*n+c]:S(0));sum=clamp(sum,S(0),S(1));}
    else{sum=D(S(0));for(int k=0;k<coefficients;++k){int64_t index=(int64_t(n)*coefficients+k)*3+c;
      sum=sum+basis[k]*D(sh[index],J?sh_d[index]:S(0));}sum=sum+D(S(.5));if(sum.v<=0)sum=D(0);}
    colors[c]=sum;
  }
  D luminance=D(S(.299))*colors[0]+D(S(.587))*colors[1]+D(S(.114))*colors[2];
  S* out=output+28LL*n;
  out[0]=u.v;out[1]=v.v;out[2]=u.d;out[3]=v.d;
  out[4]=Q[0];out[5]=Q[1];out[6]=Q[3];out[7]=Qd[0];out[8]=Qd[1];out[9]=Qd[3];
  out[10]=luminance.v;out[11]=luminance.d;out[12]=opacity[n];out[13]=J?opacity_d[n]:S(0);
  for(int c=0;c<3;++c)out[14+c]=colors[c].v;
  out[17]=Z.v;out[18]=radius;out[19]=valid?S(1):S(0);
  for(int k=0;k<4;++k){out[20+k]=Q[k];out[24+k]=Qd[k];}
  valid_output[n]=valid;
  int nx=(W+15)/16,ny=(H+15)/16;
  int* bound=parent_bounds+4LL*n;
  if(valid&&isfinite(u.v+v.v+radius)){
    bound[0]=int(fmin(S(nx),fmax(S(0),floor((u.v-radius)/S(16)))));
    bound[1]=int(fmin(S(ny),fmax(S(0),floor((v.v-radius)/S(16)))));
    bound[2]=int(fmin(S(nx),fmax(S(0),ceil((u.v+radius)/S(16)))));
    bound[3]=int(fmin(S(ny),fmax(S(0),ceil((v.v+radius)/S(16)))));
  }else for(int k=0;k<4;++k)bound[k]=0;
}
}

std::vector<torch::Tensor> project_gaussians_cuda(std::vector<torch::Tensor> a,
  int64_t H,int64_t W,int64_t native_H,int64_t native_W,int64_t ox,int64_t oy,
  double near,double far,double eps2d,double radius_factor,bool derivatives){
  TORCH_CHECK(a.size()==13,"Projection expects 13 tensor inputs");
  TORCH_CHECK(a[0].is_cuda()&&a[0].dim()==2&&a[0].size(1)==3,"CUDA N x 3 means required");
  auto type=a[0].scalar_type();int64_t N=a[0].size(0);
  TORCH_CHECK(type==torch::kFloat32||type==torch::kFloat64,"Projection supports float32/float64 only");
  for(auto& tensor:a)TORCH_CHECK(tensor.is_cuda()&&tensor.device()==a[0].device()&&
    tensor.scalar_type()==type&&tensor.is_contiguous(),"Uniform contiguous CUDA projection inputs required");
  TORCH_CHECK(a[1].sizes()==a[0].sizes()&&a[2].dim()==2&&a[2].size(0)==N&&a[2].size(1)==4&&
    a[3].numel()==N&&a[4].dim()==3&&a[4].size(0)==N&&a[4].size(2)==3,"Invalid Gaussian shapes");
  int coefficients=a[4].size(1);
  TORCH_CHECK(coefficients==1||coefficients==4||coefficients==9||coefficients==16,"Unsupported SH degree");
  TORCH_CHECK(a[10].numel()==16&&a[12].numel()==9,"Invalid camera projection inputs");
  if(derivatives){for(int k=0;k<5;++k)TORCH_CHECK(a[k+5].sizes()==a[k].sizes(),"Invalid Gaussian tangent shape");
    TORCH_CHECK(a[11].numel()==16,"Invalid camera tangent shape");}
  TORCH_CHECK(H>0&&W>0&&native_H>0&&native_W>0&&near>0&&far>near&&eps2d>0&&radius_factor>0,"Invalid projection settings");
  c10::cuda::CUDAGuard guard(a[0].device());
  auto packed=torch::empty({N,28},a[0].options()),valid=torch::empty({N},a[0].options().dtype(torch::kBool));
  auto bounds=torch::empty({N,4},a[0].options().dtype(torch::kInt32));
  if(N){AT_DISPATCH_FLOATING_TYPES(type,"project_gaussians_cuda",[&]{
    auto launch=[&](auto tag){constexpr bool J=decltype(tag)::value;
      projection_kernel<scalar_t,J><<<(N+127)/128,128,0,c10::cuda::getCurrentCUDAStream()>>>(
        a[0].data_ptr<scalar_t>(),a[1].data_ptr<scalar_t>(),a[2].data_ptr<scalar_t>(),a[3].data_ptr<scalar_t>(),a[4].data_ptr<scalar_t>(),
        J?a[5].data_ptr<scalar_t>():nullptr,J?a[6].data_ptr<scalar_t>():nullptr,J?a[7].data_ptr<scalar_t>():nullptr,
        J?a[8].data_ptr<scalar_t>():nullptr,J?a[9].data_ptr<scalar_t>():nullptr,a[10].data_ptr<scalar_t>(),
        J?a[11].data_ptr<scalar_t>():nullptr,a[12].data_ptr<scalar_t>(),N,coefficients,H,W,native_H,native_W,ox,oy,
        scalar_t(near),scalar_t(far),scalar_t(eps2d),scalar_t(radius_factor),packed.data_ptr<scalar_t>(),valid.data_ptr<bool>(),bounds.data_ptr<int>());
    };
    if(derivatives)launch(std::true_type{});else launch(std::false_type{});
  });C10_CUDA_KERNEL_LAUNCH_CHECK();}
  return {packed,valid,bounds};
}
