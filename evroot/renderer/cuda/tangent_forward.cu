// Analytic luminance compositing with time tangents (sidecar; not a gsplat edit).
// Aligned to gsplat classic: pixel centers +0.5, alpha < 1/255 skip, radius cull.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace {

__device__ inline float clampf(float x, float lo, float hi) {
  return fminf(hi, fmaxf(lo, x));
}

__global__ void composite_luminance_tangent_kernel(
    const int N, const int H, const int W, const int tile_size,
    const float* __restrict__ u,
    const float* __restrict__ v,
    const float* __restrict__ u_dt,
    const float* __restrict__ v_dt,
    const float* __restrict__ Q,      // [N,2,2]
    const float* __restrict__ Q_dt,   // [N,2,2]
    const float* __restrict__ y,
    const float* __restrict__ y_dt,
    const float* __restrict__ opac,
    const float* __restrict__ opac_dt,
    const bool* __restrict__ valid,
    const float* __restrict__ radius,
    const float tau_max,
    const float bg,
    const float alpha_eps,
    float* __restrict__ Y_out,
    float* __restrict__ Y_dt_out,
    float* __restrict__ alpha_out,
    float* __restrict__ dalpha_out,
    int* __restrict__ contrib_out
) {
  const int pix = blockIdx.x * blockDim.x + threadIdx.x;
  const int npix = H * W;
  if (pix >= npix) return;
  const int py = pix / W;
  const int px = pix - py * W;
  // gsplat pixel centers
  const float gx = (float)px + 0.5f;
  const float gy = (float)py + 0.5f;
  const int pixel_tile_x = px / tile_size;
  const int pixel_tile_y = py / tile_size;
  const int tile_width = (W + tile_size - 1) / tile_size;
  const int tile_height = (H + tile_size - 1) / tile_size;

  float T = 1.f;
  float T_dt = 0.f;
  float Y = 0.f;
  float Y_dt = 0.f;
  float alpha = 0.f;
  float dalpha = 0.f;
  int contrib = 0;

  for (int i = 0; i < N; ++i) {
    if (!valid[i]) continue;
    const float rad = radius[i];
    if (rad <= 0.f) continue;
    // Match gsplat isect_tiles.cu exactly: radius selects whole tiles, and
    // sigma/alpha below decides support for each pixel inside a candidate tile.
    const int tile_min_x = max(0, min(tile_width, (int)floorf((u[i] - rad) / tile_size)));
    const int tile_max_x = max(0, min(tile_width, (int)ceilf((u[i] + rad) / tile_size)));
    const int tile_min_y = max(0, min(tile_height, (int)floorf((v[i] - rad) / tile_size)));
    const int tile_max_y = max(0, min(tile_height, (int)ceilf((v[i] + rad) / tile_size)));
    if (pixel_tile_x < tile_min_x || pixel_tile_x >= tile_max_x ||
        pixel_tile_y < tile_min_y || pixel_tile_y >= tile_max_y) continue;
    const float dx = gx - u[i];
    const float dy = gy - v[i];
    // Radius selects tile candidates upstream; pixel test is sigma/alpha, not a circle.
    const float a = Q[i * 4 + 0];
    const float b = Q[i * 4 + 1];
    const float c = Q[i * 4 + 3];
    const float adt = Q_dt[i * 4 + 0];
    const float bdt = Q_dt[i * 4 + 1];
    const float cdt = Q_dt[i * 4 + 3];
    const float Qd0 = a * dx + b * dy;
    const float Qd1 = b * dx + c * dy;
    const float p = -0.5f * (dx * Qd0 + dy * Qd1);
    const float dx_dt = -u_dt[i];
    const float dy_dt = -v_dt[i];
    const float Qdot0 = adt * dx + bdt * dy;
    const float Qdot1 = bdt * dx + cdt * dy;
    const float p_dt = -0.5f * (dx * Qdot0 + dy * Qdot1 + 2.f * (dx_dt * Qd0 + dy_dt * Qd1));
    const float pc = fmaxf(p, -50.f);
    const float g = expf(pc);
    const float g_dt = g * p_dt;
    float tau = clampf(opac[i] * g, 0.f, tau_max);
    // gsplat: skip alpha < 1/255 (no T update)
    if (tau < alpha_eps) continue;
    // next_T <= 1e-4: stop without accumulating the gaussian that triggers exit.
    const float next_T = T * (1.f - tau);
    if (next_T <= 1e-4f) break;
    float tau_dt = opac_dt[i] * g + opac[i] * g_dt;
    if (tau >= tau_max - 1e-12f) tau_dt = 0.f;
    const float w = T * tau;
    const float w_dt = T_dt * tau + T * tau_dt;
    Y += w * y[i];
    Y_dt += w_dt * y[i] + w * y_dt[i];
    alpha += w;
    dalpha += w_dt;
    if (w > 1e-8f) contrib += 1;
    const float T_new = T * (1.f - tau);
    const float T_dt_new = T_dt * (1.f - tau) - T * tau_dt;
    T = T_new;
    T_dt = T_dt_new;
  }

  Y += T * bg;
  Y_dt += T_dt * bg;
  Y_out[pix] = Y;
  Y_dt_out[pix] = Y_dt;
  alpha_out[pix] = alpha;
  dalpha_out[pix] = dalpha;
  contrib_out[pix] = contrib;
}

}  // namespace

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
    cudaStream_t stream
) {
  const int npix = H * W;
  const int threads = 256;
  const int blocks = (npix + threads - 1) / threads;
  composite_luminance_tangent_kernel<<<blocks, threads, 0, stream>>>(
      N, H, W, tile_size, u, v, u_dt, v_dt, Q, Q_dt, y, y_dt, opac, opac_dt, valid, radius,
      tau_max, bg, alpha_eps, Y_out, Y_dt_out, alpha_out, dalpha_out, contrib_out);
}
