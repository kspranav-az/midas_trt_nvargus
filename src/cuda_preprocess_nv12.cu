#include <cuda_runtime.h>

#define NET_W 256
#define NET_H 256

__global__ void preprocess_nv12_kernel(
    const unsigned char* yPlane,
    float* output,
    int inW,
    int inH)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= NET_W || y >= NET_H) return;

    int sx = x * inW / NET_W;
    int sy = y * inH / NET_H;

    float v = yPlane[sy * inW + sx] / 255.0f;
    int idx = y * NET_W + x;

    // MiDaS normalization (RGB replicated from Y)
    output[idx + 0 * NET_W * NET_H] = (v - 0.485f) / 0.229f;
    output[idx + 1 * NET_W * NET_H] = (v - 0.456f) / 0.224f;
    output[idx + 2 * NET_W * NET_H] = (v - 0.406f) / 0.225f;
}

extern "C"
void cuda_preprocess_nv12(
    unsigned char* yPlane,
    float* output,
    int width,
    int height,
    cudaStream_t stream)
{
    dim3 block(16, 16);
    dim3 grid((NET_W + 15) / 16, (NET_H + 15) / 16);

    preprocess_nv12_kernel<<<grid, block, 0, stream>>>(
        yPlane, output, width, height);
}

