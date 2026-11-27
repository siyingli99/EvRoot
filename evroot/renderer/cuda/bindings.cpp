#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <vector>

extern "C" void launch_composite_luminance_tangent(
    int N, int H, int W, int tile_size,
    const float* u, const float* v, const float* u_dt, const float* v_dt,
    const float* Q, const float* Q_dt,
    const float* y, const float* y_dt,
    const float* opac, const float* opac_dt,
    const bool* valid,
    const float* radius,
    float tau_max, float bg, float alpha_eps,
    float* Y_out, float* Y_dt_out, float* alpha_out, float* dalpha_out, int* contrib_out,
    cudaStream_t stream);

std::vector<torch::Tensor> composite_luminance_tangent(
    torch::Tensor u,
    torch::Tensor v,
    torch::Tensor u_dt,
    torch::Tensor v_dt,
    torch::Tensor Q,
    torch::Tensor Q_dt,
    torch::Tensor y,
    torch::Tensor y_dt,
    torch::Tensor opac,
    torch::Tensor opac_dt,
    torch::Tensor valid,
    torch::Tensor radius,
    int64_t H,
    int64_t W,
    int64_t tile_size,
    double tau_max,
    double bg,
    double /*eps*/,
    double alpha_eps
) {
  TORCH_CHECK(u.is_cuda(), "u must be CUDA");
  TORCH_CHECK(Q.dim() == 3 && Q.size(1) == 2 && Q.size(2) == 2, "Q must be [N,2,2]");
  TORCH_CHECK(radius.is_cuda() && radius.size(0) == u.size(0), "radius must be [N] CUDA");
  TORCH_CHECK(tile_size > 0, "tile_size must be positive");
  const int N = static_cast<int>(u.size(0));
  auto opts_f = u.options().dtype(torch::kFloat32);
  auto opts_i = u.options().dtype(torch::kInt32);
  auto Y = torch::zeros({H, W}, opts_f);
  auto Y_dt = torch::zeros({H, W}, opts_f);
  auto alpha = torch::zeros({H, W}, opts_f);
  auto dalpha = torch::zeros({H, W}, opts_f);
  auto contrib = torch::zeros({H, W}, opts_i);

  launch_composite_luminance_tangent(
      N, static_cast<int>(H), static_cast<int>(W), static_cast<int>(tile_size),
      u.contiguous().data_ptr<float>(),
      v.contiguous().data_ptr<float>(),
      u_dt.contiguous().data_ptr<float>(),
      v_dt.contiguous().data_ptr<float>(),
      Q.contiguous().data_ptr<float>(),
      Q_dt.contiguous().data_ptr<float>(),
      y.contiguous().data_ptr<float>(),
      y_dt.contiguous().data_ptr<float>(),
      opac.contiguous().data_ptr<float>(),
      opac_dt.contiguous().data_ptr<float>(),
      valid.contiguous().data_ptr<bool>(),
      radius.contiguous().data_ptr<float>(),
      static_cast<float>(tau_max),
      static_cast<float>(bg),
      static_cast<float>(alpha_eps),
      Y.data_ptr<float>(),
      Y_dt.data_ptr<float>(),
      alpha.data_ptr<float>(),
      dalpha.data_ptr<float>(),
      contrib.data_ptr<int>(),
      at::cuda::getCurrentCUDAStream());

  return {Y, Y_dt, alpha, dalpha, contrib};
}

std::vector<torch::Tensor> composite_tiled(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t,int64_t,int64_t,double,double,double,double,bool,int64_t,double,bool);
std::vector<torch::Tensor> solve_hermite_cuda(torch::Tensor,double,double,double,double,int64_t,bool,bool);
std::vector<torch::Tensor> solve_embedded_hermite_cuda(torch::Tensor,double,double,double,double,int64_t);
std::vector<torch::Tensor> composite_rgb_tiled(torch::Tensor,torch::Tensor,torch::Tensor,int64_t,int64_t,double,bool,int64_t,double);
std::vector<torch::Tensor> project_gaussians_cuda(std::vector<torch::Tensor>,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,double,double,double,double,bool);
std::vector<torch::Tensor> dense_linear_events_cuda(torch::Tensor,torch::Tensor,torch::Tensor,double,double,int64_t,int64_t);
std::vector<torch::Tensor> control_embedded_hermite_cuda(torch::Tensor,torch::Tensor,double,double,double,double,int64_t,double,double);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.attr("TILE_INDEX_ABI") = 5;
  m.attr("VISIBILITY_SIGNATURE_ABI") = 1;
  m.def("composite_rgb_tiled", &composite_rgb_tiled);
  m.def("project_gaussians_cuda", &project_gaussians_cuda);
  m.def("dense_linear_events_cuda", &dense_linear_events_cuda);
  m.def("composite_tiled", &composite_tiled);
  m.def("solve_hermite_cuda", &solve_hermite_cuda);
  m.def("solve_embedded_hermite_cuda", &solve_embedded_hermite_cuda);
  m.def("control_embedded_hermite_cuda", &control_embedded_hermite_cuda);
  m.def("composite_luminance_tangent", &composite_luminance_tangent,
        "Composite luminance + analytic time tangent (gsplat-aligned)");
}
