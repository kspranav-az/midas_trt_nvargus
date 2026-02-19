#include <cuda_runtime.h>
#include <math_constants.h>

extern "C" __global__
void virtual_lidar_kernel(
    const float* depth,
    float* lidar,
    int width,
    int height,
    float fx,
    float cx,
    float fov,
    int rays,
    int rows,
    float min_r,
    float max_r)
{
    int ray = blockIdx.x * blockDim.x + threadIdx.x;
    if (ray >= rays) return;

    float angle = (-0.5f * fov) + fov * (float(ray) / float(rays));
    float tan_a = tanf(angle);

    float best = max_r;

    /* Sample multiple rows for robustness */
    for (int r = 0; r < rows; r++) {
        int y = (height / 2) + (r - rows / 2);
        if (y < 0 || y >= height) continue;

        int x = int(cx + fx * tan_a);
        if (x < 0 || x >= width) continue;

        float d = depth[y * width + x];
        if (d > min_r && d < best)
            best = d;
    }

    lidar[ray] = best;
}

extern "C"
void cuda_virtual_lidar(
    const float* depth,
    float* lidar,
    int width,
    int height,
    float fx,
    float cx,
    float fov,
    int rays,
    int rows,
    float min_r,
    float max_r)
{
    dim3 block(128);
    dim3 grid((rays + block.x - 1) / block.x);

    virtual_lidar_kernel<<<grid, block>>>(
        depth,
        lidar,
        width,
        height,
        fx,
        cx,
        fov,
        rays,
        rows,
        min_r,
        max_r
    );
}

