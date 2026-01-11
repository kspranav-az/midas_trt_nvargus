#pragma once

#ifdef __cplusplus
extern "C" {
#endif

void cuda_preprocess(
    unsigned char* d_input,
    float* d_output,
    int in_w, int in_h,
    int out_w, int out_h
);

#ifdef __cplusplus
}
#endif

