#include <cuda_runtime.h>
#include <stdint.h>
#include "cuda_preprocess.h"

__global__ void preprocess_kernel(
    unsigned char* input,
    float* output,
    int in_w, int in_h,
    int out_w, int out_h)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= out_w || y >= out_h) return;

    int src_x = x * in_w / out_w;
    int src_y = y * in_h / out_h;

    int src_idx = (src_y * in_w + src_x) * 3;
    int dst_idx = y * out_w + x;

    float r = input[src_idx + 0] / 255.0f;
    float g = input[src_idx + 1] / 255.0f;
    float b = input[src_idx + 2] / 255.0f;

    output[dst_idx + 0 * out_w * out_h] = (r - 0.485f) / 0.229f;
    output[dst_idx + 1 * out_w * out_h] = (g - 0.456f) / 0.224f;
    output[dst_idx + 2 * out_w * out_h] = (b - 0.406f) / 0.225f;
}

void cuda_preprocess(
    unsigned char* d_input,
    float* d_output,
    int in_w, int in_h,
    int out_w, int out_h)
{
    dim3 block(16, 16);
    dim3 grid(
        (out_w + block.x - 1) / block.x,
        (out_h + block.y - 1) / block.y);

    preprocess_kernel<<<grid, block>>>(
        d_input, d_output,
        in_w, in_h,
        out_w, out_h);
}

/* ================= NV12 → RGB (on GPU) ================= */

__device__ uint8_t clamp8(int v)
{
    v = v < 0 ? 0 : v;
    v = v > 255 ? 255 : v;
    return static_cast<uint8_t>(v);
}

__global__ void nv12_to_rgb_kernel(
    const uint8_t* y_plane,
    const uint8_t* uv_plane,
    uint8_t* rgb,
    int width,
    int height,
    int y_pitch,
    int uv_pitch)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int y_idx = y * y_pitch + x;
    int uv_row = y / 2;
    int uv_col = (x / 2) * 2;
    int uv_idx = uv_row * uv_pitch + uv_col;

    int Y = y_plane[y_idx];
    int U = uv_plane[uv_idx] - 128;
    int V = uv_plane[uv_idx + 1] - 128;

    int R = Y + (409 * V >> 8);
    int G = Y - (100 * U >> 8) - (208 * V >> 8);
    int B = Y + (516 * U >> 8);

    int rgb_idx = (y * width + x) * 3;
    rgb[rgb_idx + 0] = clamp8(R);
    rgb[rgb_idx + 1] = clamp8(G);
    rgb[rgb_idx + 2] = clamp8(B);
}

extern "C"
void cuda_nv12_to_rgb(
    const uint8_t* d_y,
    const uint8_t* d_uv,
    uint8_t* d_rgb,
    int width,
    int height,
    int y_pitch,
    int uv_pitch)
{
    dim3 block(16, 16);
    dim3 grid(
        (width  + block.x - 1) / block.x,
        (height + block.y - 1) / block.y);

    nv12_to_rgb_kernel<<<grid, block>>>(
        d_y, d_uv, d_rgb,
        width, height,
        y_pitch, uv_pitch);
}
