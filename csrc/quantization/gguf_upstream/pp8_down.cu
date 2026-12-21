// SPDX-License-Identifier: Apache-2.0
// 128-row PP8 prefill only. Reuse pinned GGML dot products and reduction order.
#include "vecdotq.cuh"
#include <cuda_fp16.h>

// Separate ABIs keep the byte-incompatible expert formats isolated.
#ifdef PP8_IQ3_XXS
#define PP8_DOWN_ENTRY pp8_xxs
#define PP8_DOWN_DOT vec_dot_iq3_xxs_q8_1
constexpr auto down_type = GGML_TYPE_IQ3_XXS;
#else
#define PP8_DOWN_ENTRY pp8_down
#define PP8_DOWN_DOT vec_dot_iq3_s_q8_1
constexpr auto down_type = GGML_TYPE_IQ3_S;
#endif

namespace {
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


// Exactly 128 tokens x six experts. Sort the work list only; output stays
// in original top-k order for the subsequent FP32 combination.
constexpr int K = 2304;
constexpr int M = 5120;
constexpr int ROWS = 4;
constexpr int ROUTES = 128 * 6;
constexpr int WARPS = 4;
constexpr int EXPERTS = 384;
__global__ void down_iq3(const void* w, const block_q8_1* x,
                         const int* ids, const int* order, half* out) {
    constexpr int QK = ggml_cuda_type_traits<down_type>::qk;
    constexpr int QI = ggml_cuda_type_traits<down_type>::qi;
    constexpr int V = 2;
    constexpr int stride = QI / V;
    static_assert(K % QK == 0 && 32 % stride == 0 && M % ROWS == 0);
    static_assert(ROUTES % WARPS == 0 && (ROUTES * K) % 256 == 0);
    int route = order[blockIdx.y * blockDim.y + threadIdx.y];
    if (unsigned(route) >= ROUTES) return;
    int e = ids[route];
    int row = blockIdx.x * ROWS;
    const block_q8_1* activation = x + route * (K / 32);
    float acc[ROWS] = {};
    int lane = threadIdx.x;
    if (unsigned(e) < EXPERTS) {
        for (int b = lane / stride; b < K / QK; b += 32 / stride) {
            int offset = (e * M + row) * (K / QK) + b;
            #pragma unroll
            for (int j = 0; j < ROWS; ++j)
                acc[j] += PP8_DOWN_DOT(w, activation + b * (QK / 32),
                                offset + j * (K / QK), V * (lane % stride));
        }
    }
    #pragma unroll
    for (int j = 0; j < ROWS; ++j) acc[j] = warp_reduce_sum<32>(acc[j]);
    if (lane < ROWS) out[route * M + row + lane] = __float2half_rn(acc[lane]);
}
} // namespace

extern "C" int PP8_DOWN_ENTRY(const half* x, const void* w, const int* ids,
                        const int* order, half* out, block_q8_1* q, cudaStream_t stream) {
    quantize_rows<<<ROUTES*K/256,256,0,stream>>>(x,q,ROUTES*K);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return int(err);
    down_iq3<<<dim3(M/ROWS,ROUTES/WARPS),dim3(32,WARPS),0,stream>>>(w,q,ids,order,out);
    return int(cudaGetLastError());
}
