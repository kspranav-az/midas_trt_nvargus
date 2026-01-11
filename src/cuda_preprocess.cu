#include <cuda_runtime.h>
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

