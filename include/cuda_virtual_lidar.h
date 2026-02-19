#pragma once

#ifdef __cplusplus
extern "C" {
#endif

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
    float max_r
);

#ifdef __cplusplus
}
#endif

