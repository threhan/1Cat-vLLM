// SPDX-License-Identifier: Apache-2.0
// Separate SM70 builds for 128-token prefill and eight-slot decode. Reuse pinned GGML dot products and reduction order.
#include "vecdotq.cuh"
#include <cuda_fp16.h>

namespace {
#ifdef PP8_DECODE8
constexpr int TOKENS = 8;
#define PP8_ENTRY pp8_decode8
#else
constexpr int TOKENS = 128;
#define PP8_ENTRY pp8_attention
#endif
constexpr int SAMPLES = TOKENS * 8;
__global__ void quantize_rows(const half* x, block_q8_1* dest, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float xi = __half2float(x[i]);
    float amax = warp_reduce_max<32>(fabsf(xi));
    float sum = warp_reduce_sum<32>(xi);
    float d = amax / 127.0f;
    block_q8_1 &b = dest[i / 32];
    b.qs[i % 32] = amax == 0.0f ? 0 : roundf(xi / d);
    if (i % 32 == 0) b.ds = make_half2(d, sum);
}


// [TOKENS, 8 groups, 4096] -> [TOKENS, 8, 1024]. Each group shares
// one 1024-row matrix. Launch all tokens of the same group together so
// the warp dot products use the same tiles from L2. The write addresses
// retain the original token-major order, without a permutation tensor.
template <ggml_type T, int WARPS>
__global__ void output_a(const void* __restrict__ w, const block_q8_1* __restrict__ x,
                         half* __restrict__ out) {
    constexpr int QK = ggml_cuda_type_traits<T>::qk;
    constexpr int QI = ggml_cuda_type_traits<T>::qi;
    constexpr int V = T == GGML_TYPE_Q6_K ? VDR_Q6_K_Q8_1_MMVQ : VDR_Q8_0_Q8_1_MMVQ;
    constexpr int stride = QI / V;
    constexpr int blocks = 4096 / QK;
    static_assert(4096 % QK == 0 && 32 % stride == 0 && TOKENS % WARPS == 0);
    const int token = blockIdx.y * WARPS + threadIdx.y;
    const int group = blockIdx.z;
    const int sample = token * 8 + group;
    const int row = blockIdx.x * 4;
    const int lane = threadIdx.x;
    const block_q8_1* input = x + sample * (4096 / QK8_1);
    float acc[4] = {};
    for (int b = lane / stride; b < blocks; b += 32 / stride) {
        const block_q8_1* y = input + b * (QK / QK8_1);
        const int qs = V * (lane % stride);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int at = (group * 1024 + row + j) * blocks + b;
            if constexpr (T == GGML_TYPE_Q6_K) {
                acc[j] += vec_dot_q6_K_q8_1(w, y, at, qs);
            } else {
                acc[j] += vec_dot_q8_0_q8_1(w, y, at, qs);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = warp_reduce_sum<32>(acc[j]);
    if (lane < 4) out[sample * 1024 + row + lane] = __float2half_rn(acc[lane]);
}
}  // namespace

static_assert(sizeof(block_q8_1) == 36);
extern "C" int PP8_ENTRY(const half* x, const void* w, half* out,
                             block_q8_1* q, int type, cudaStream_t stream) {
    if (type != GGML_TYPE_Q8_0 && type != GGML_TYPE_Q6_K) return -1;
    quantize_rows<<<SAMPLES * 4096 / 256, 256, 0, stream>>>(x, q, SAMPLES * 4096);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return int(err);
    if (type == GGML_TYPE_Q8_0) {
        output_a<GGML_TYPE_Q8_0, 2><<<dim3(256, TOKENS / 2, 8), dim3(32, 2), 0, stream>>>(w, q, out);
    } else {
        output_a<GGML_TYPE_Q6_K, 4><<<dim3(256, TOKENS / 4, 8), dim3(32, 4), 0, stream>>>(w, q, out);
    }
    return int(cudaGetLastError());
}
