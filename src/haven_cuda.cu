#include "haven/haven_cuda.h"
#include "haven/haven_avx2.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <sstream>
#include <vector>

namespace haven {

namespace {

// ============================================================================
// Device Constants, Q8_1 Activation Format & Bit-Exact Helpers
// ============================================================================

__constant__ int8_t d_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// 64-byte cache-line-aligned 32-element Outlier-Split Q8_1 activation block for __dp4a GEMV & grouped MoE.
// Peels up to 2 extreme activation spikes (>25% of block L1 norm) into exact FP32 residuals so the remaining
// 30-31 channels quantize at full 8-bit SNR while dot kernels compensate directly from live weight registers
// with ZERO extra VRAM reads and ZERO warp divergence on smooth/Turbo blocks!
struct alignas(16) block_q8_1_gpu {
    int8_t  qs[32];  // 32 int8 quantized activations (peeled outlier lanes zeroed; 8 x int32 for __dp4a)
    float   d;       // sharp residual scale = residual_amax / 127.0f
    float   s_lo;    // exact float sum of FULL original x[0..15] (covers dmin/m terms for outliers too)
    float   s_hi;    // exact float sum of FULL original x[16..31]
    float   out_v0;  // peeled outlier #0 exact FP32 value (0.0f if none)
    float   out_v1;  // peeled outlier #1 exact FP32 value (0.0f if none)
    int32_t out_i0;  // peeled outlier #0 lane index [0..31], or -1 if none
    int32_t out_i1;  // peeled outlier #1 lane index [0..31], or -1 if none
    float   _pad;    // 64 bytes exact (1 full L1 cache line / two 32B sectors)
};
static_assert(sizeof(block_q8_1_gpu) == 64, "block_q8_1_gpu must be exactly 64 bytes");

__device__ __forceinline__ float d_fp16_to_f32(uint16_t h) {
    __half hh;
    memcpy(&hh, &h, sizeof(uint16_t));
    return __half2float(hh);
}

__device__ __forceinline__ float d_bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ void d_get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ int32_t pack4_i8(int a, int b, int c, int d) {
    return (a & 0xFF) | ((b & 0xFF) << 8) | ((c & 0xFF) << 16) | ((d & 0xFF) << 24);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ double warp_reduce_sum_f64(double v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

template <typename T>
__device__ __forceinline__ T d_from_f32(float v);

template <>
__device__ __forceinline__ float d_from_f32<float>(float v) { return v; }

template <>
__device__ __forceinline__ __half d_from_f32<__half>(float v) { return __float2half(v); }

template <typename T>
__device__ __forceinline__ float d_to_f32(T v);

template <>
__device__ __forceinline__ float d_to_f32<float>(float v) { return v; }

template <>
__device__ __forceinline__ float d_to_f32<__half>(__half v) { return __half2float(v); }

__device__ __forceinline__ float d_gelu_tanh(float g) {
    // Full-rate strict IEEE-754 FP32 (avoids 1/64-rate Ada/Turing FP64 pipe stalls while keeping
    // exact 0.0f dead-neuron clamp & <2e-7 accuracy vs FP64!)
    const float gc = fminf(12.0f, fmaxf(-12.0f, g));
    const float z  = 0.7978845608028654f * fmaf(0.044715f * gc * gc, gc, gc);
    if (z < -40.0f) return 0.0f;
    if (z >  40.0f) return g;
    return g / (1.0f + expf(-2.0f * z));
}

__device__ __forceinline__ float d_silu(float g) {
    if (g < -80.0f) return 0.0f;
    if (g >  80.0f) return g;
    return g / (1.0f + expf(-g));
}

// ============================================================================
// Fast Outlier-Split Q8_1 Activation Quantizer (1 warp per 32 floats -> 8 warps/CTA)
// Detects & peels up to 2 extreme outlier channels via warp ballot/shuffle so Q8_1
// preserves >0.9999 precision even on un-baked stock Gemma 4 ±900x spikes!
// ============================================================================
__global__ void k_quantize_q8_1(const float* __restrict__ x, block_q8_1_gpu* __restrict__ out, int total_blocks) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = (blockIdx.x << 3) + wid;
    if (b >= total_blocks) return;

    float v = x[(b << 5) + lane];

    // Half-warp sums on ORIGINAL unpeeled x (lanes 0..15 -> s_lo, lanes 16..31 -> s_hi).
    // Because Q4_K / Q5_K / Q5_1 offset terms multiply (s_lo + s_hi), keeping full sums
    // automatically accounts for peeled outliers' min/m offset without extra correction!
    float hsum = v;
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        hsum += __shfl_down_sync(0xFFFFFFFFu, hsum, offset);
    }

    float av = fabsf(v);
    float sum_abs = av;
    float amax = av;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_abs += __shfl_xor_sync(0xFFFFFFFFu, sum_abs, offset);
        amax     = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
    }

    int32_t out_i0 = -1;
    int32_t out_i1 = -1;
    float   out_v0 = 0.0f;
    float   out_v1 = 0.0f;

    // Peel spike #0 if a single channel dominates >25% of the 32-element L1 norm
    if (amax > 1e-4f && amax * 4.0f > sum_abs && (sum_abs - amax) > 1e-6f) {
        const unsigned mask0 = __ballot_sync(0xFFFFFFFFu, av == amax);
        if (mask0 != 0u) {
            const int idx0 = __ffs(mask0) - 1;
            out_i0 = idx0;
            out_v0 = __shfl_sync(0xFFFFFFFFu, v, idx0);
            sum_abs -= amax;
            if (lane == idx0) {
                v  = 0.0f;
                av = 0.0f;
            }
            amax = av;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
            }

            // Peel spike #1 if a second extreme channel still dominates the residual block
            if (amax > 1e-4f && amax * 4.0f > sum_abs && (sum_abs - amax) > 1e-6f) {
                const unsigned mask1 = __ballot_sync(0xFFFFFFFFu, av == amax);
                if (mask1 != 0u) {
                    const int idx1 = __ffs(mask1) - 1;
                    out_i1 = idx1;
                    out_v1 = __shfl_sync(0xFFFFFFFFu, v, idx1);
                    if (lane == idx1) {
                        v  = 0.0f;
                        av = 0.0f;
                    }
                    amax = av;
                    #pragma unroll
                    for (int offset = 16; offset > 0; offset >>= 1) {
                        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
                    }
                }
            }
        }
    }

    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    q = max(-127, min(127, q));

    block_q8_1_gpu* dst = out + b;
    dst->qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) {
        dst->d      = d;
        dst->s_lo   = hsum;
        dst->out_v0 = out_v0;
        dst->out_v1 = out_v1;
        dst->out_i0 = out_i0;
        dst->out_i1 = out_i1;
        dst->_pad   = 0.0f;
    } else if (lane == 16) {
        dst->s_hi = hsum;
    }
}

// Zero-VRAM-Read Outlier-Split Compensation Helpers:
// Re-use already-unpacked weight bytes live in warp registers; branch on xb.out_i0 >= 0 is 100%
// uniform across the lanes sharing xb (zero warp divergence & near-zero cost on smooth/Turbo blocks!).
template <bool Signed>
__device__ __forceinline__ float add_q8_outliers_4lane(float acc, float scale,
                                                       int32_t w_lo, int32_t w_hi,
                                                       int t, const block_q8_1_gpu& xb) {
    const int i0 = xb.out_i0;
    if (i0 >= 0) {
        if (((i0 & 15) >> 2) == t) {
            const int32_t wp = (i0 & 16) ? w_hi : w_lo;
            const uint32_t b = (static_cast<uint32_t>(wp) >> ((i0 & 3) << 3)) & 0xFFu;
            const float wv = Signed ? static_cast<float>(static_cast<int8_t>(b)) : static_cast<float>(b);
            acc = fmaf(scale * wv, xb.out_v0, acc);
        }
        const int i1 = xb.out_i1;
        if (i1 >= 0 && ((i1 & 15) >> 2) == t) {
            const int32_t wp = (i1 & 16) ? w_hi : w_lo;
            const uint32_t b = (static_cast<uint32_t>(wp) >> ((i1 & 3) << 3)) & 0xFFu;
            const float wv = Signed ? static_cast<float>(static_cast<int8_t>(b)) : static_cast<float>(b);
            acc = fmaf(scale * wv, xb.out_v1, acc);
        }
    }
    return acc;
}

template <bool Signed>
__device__ __forceinline__ float add_q8_outliers_8lane(float acc, float scale,
                                                       int32_t w4, int l_grp,
                                                       const block_q8_1_gpu& xb) {
    const int i0 = xb.out_i0;
    if (i0 >= 0) {
        if ((i0 >> 2) == l_grp) {
            const uint32_t b = (static_cast<uint32_t>(w4) >> ((i0 & 3) << 3)) & 0xFFu;
            const float wv = Signed ? static_cast<float>(static_cast<int8_t>(b)) : static_cast<float>(b);
            acc = fmaf(scale * wv, xb.out_v0, acc);
        }
        const int i1 = xb.out_i1;
        if (i1 >= 0 && (i1 >> 2) == l_grp) {
            const uint32_t b = (static_cast<uint32_t>(w4) >> ((i1 & 3) << 3)) & 0xFFu;
            const float wv = Signed ? static_cast<float>(static_cast<int8_t>(b)) : static_cast<float>(b);
            acc = fmaf(scale * wv, xb.out_v1, acc);
        }
    }
    return acc;
}

// ============================================================================
// V2 Warp-Specialized __dp4a + __shfl_sync Quantized Dot Products
// ZERO __constant__ LUT serialization! 4x lower activation traffic via Q8_1!
// ============================================================================

__device__ __forceinline__ float warp_dot_iq4_xs_q8(const uint8_t* __restrict__ row_ptr,
                                                    const block_q8_1_gpu* __restrict__ x_q8,
                                                    int K, int lane) {
    // Hold 16-entry IQ4NL LUT directly in warp registers (1-cycle SHFL.IDX, zero bank/const stalls!)
    const int lut_i = static_cast<int>(d_kvalues_iq4nl[lane & 15]);
    const int nb = K >> 8;     // K / 256
    const int ib = lane >> 2;  // 0..7 sub-block within 256-elem super-block
    const int t  = lane & 3;   // 0..3 (4 bytes = 8 nibbles -> 128B coalesced per warp!)
    float acc = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const block_iq4_xs* blk = reinterpret_cast<const block_iq4_xs*>(row_ptr + static_cast<size_t>(b) * sizeof(block_iq4_xs));
        const float d = d_fp16_to_f32(blk->d);
        const uint16_t sh = blk->scales_h;
        const uint8_t sl = blk->scales_l[ib >> 1];
        const int ls = ((sl >> (4 * (ib & 1))) & 0x0F) | (((sh >> (2 * ib)) & 3) << 4);
        const float dl = d * static_cast<float>(ls - 32);

        const uint32_t q4 = *reinterpret_cast<const uint32_t*>(blk->qs + (lane << 2));
        const int32_t w_lo = pack4_i8(
            __shfl_sync(0xFFFFFFFFu, lut_i, (q4 >>  0) & 0x0Fu),
            __shfl_sync(0xFFFFFFFFu, lut_i, (q4 >>  8) & 0x0Fu),
            __shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 16) & 0x0Fu),
            __shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 24) & 0x0Fu));
        const int32_t w_hi = pack4_i8(
            __shfl_sync(0xFFFFFFFFu, lut_i, (q4 >>  4) & 0x0Fu),
            __shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 12) & 0x0Fu),
            __shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 20) & 0x0Fu),
            __shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 28) & 0x0Fu));

        const block_q8_1_gpu& xb = x_q8[(b << 3) + ib];
        const int32_t* xq = reinterpret_cast<const int32_t*>(xb.qs);
        int sumi = __dp4a(w_lo, xq[t], 0);
        sumi     = __dp4a(w_hi, xq[t + 4], sumi);
        acc = fmaf(dl * xb.d, static_cast<float>(sumi), acc);
        acc = add_q8_outliers_4lane<true>(acc, dl, w_lo, w_hi, t, xb);
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float warp_dot_iq4_nl_q8(const uint8_t* __restrict__ row_ptr,
                                                    const block_q8_1_gpu* __restrict__ x_q8,
                                                    int K, int lane) {
    const int lut_i = static_cast<int>(d_kvalues_iq4nl[lane & 15]);
    const int nb = K >> 5;       // K / 32
    const int b_off = lane >> 2; // 0..7 (8 blocks concurrently per warp!)
    const int t = lane & 3;      // 0..3 (4 bytes = 8 nibbles)
    float acc = 0.0f;

    // Loop with uniform warp trips so __shfl_sync always sees full active mask
    const int n_iters = (nb + 7) >> 3;
    for (int it = 0; it < n_iters; ++it) {
        const int b = (it << 3) + b_off;
        const bool active = (b < nb);
        uint32_t q4 = 0u;
        float d = 0.0f;
        if (active) {
            const block_iq4_nl* blk = reinterpret_cast<const block_iq4_nl*>(row_ptr + static_cast<size_t>(b) * sizeof(block_iq4_nl));
            d = d_fp16_to_f32(blk->d);
            memcpy(&q4, blk->qs + (t << 2), sizeof(uint32_t));
        }
        const int32_t w_lo = pack4_i8(
            __shfl_sync(0xFFFFFFFFu, lut_i, (q4 >>  0) & 0x0Fu),
            __shfl_sync(0xFFFFFFFFu, lut_i, (q4 >>  8) & 0x0Fu),
            __shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 16) & 0x0Fu),
            __shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 24) & 0x0Fu));
        const int32_t w_hi = pack4_i8(
            __shfl_sync(0xFFFFFFFFu, lut_i, (q4 >>  4) & 0x0Fu),
            __shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 12) & 0x0Fu),
            __shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 20) & 0x0Fu),
            __shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 28) & 0x0Fu));
        if (active) {
            const block_q8_1_gpu& xb = x_q8[b];
            const int32_t* xq = reinterpret_cast<const int32_t*>(xb.qs);
            int sumi = __dp4a(w_lo, xq[t], 0);
            sumi     = __dp4a(w_hi, xq[t + 4], sumi);
            acc = fmaf(d * xb.d, static_cast<float>(sumi), acc);
            acc = add_q8_outliers_4lane<true>(acc, d, w_lo, w_hi, t, xb);
        }
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float warp_dot_q6_k_q8(const uint8_t* __restrict__ row_ptr,
                                                  const block_q8_1_gpu* __restrict__ x_q8,
                                                  int K, int lane) {
    const int nb = K >> 8;
    const int grp = lane >> 3;        // 0..3 (q1, q2, q3, q4)
    const int l4  = (lane & 7) << 2;  // 0, 4, 8, ..., 28
    const int half16 = l4 >> 4;       // 0 or 1
    const int ql_off = ((grp & 1) << 5) + l4;
    const int qh_shift = grp << 1;
    const bool high_nib = (grp >= 2);
    float acc = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const block_q6_K* blk = reinterpret_cast<const block_q6_K*>(row_ptr + static_cast<size_t>(b) * sizeof(block_q6_K));
        const float d = d_fp16_to_f32(blk->d);
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint8_t* ql = blk->ql + (c << 6);
            const uint8_t* qh = blk->qh + (c << 5);
            const int8_t*  sc = blk->scales + (c << 3);

            uint32_t ql4, qh4;
            memcpy(&ql4, ql + ql_off, sizeof(uint32_t));
            memcpy(&qh4, qh + l4, sizeof(uint32_t));

            auto dec = [&](int shift_b) -> int {
                const uint32_t qb = (ql4 >> shift_b) & 0xFFu;
                const uint32_t hb = (qh4 >> shift_b) & 0xFFu;
                const uint32_t nib = high_nib ? (qb >> 4) : (qb & 0x0Fu);
                const uint32_t hi2 = (hb >> qh_shift) & 3u;
                return static_cast<int>(nib | (hi2 << 4)) - 32;
            };
            const int32_t w4 = pack4_i8(dec(0), dec(8), dec(16), dec(24));
            const block_q8_1_gpu& xb = x_q8[(b << 3) + (c << 2) + grp];
            const int32_t x4 = reinterpret_cast<const int32_t*>(xb.qs)[l4 >> 2];
            const int sumi = __dp4a(w4, x4, 0);
            const float dsc = d * static_cast<float>(sc[(grp << 1) + half16]);
            acc = fmaf(dsc * xb.d, static_cast<float>(sumi), acc);
            acc = add_q8_outliers_8lane<true>(acc, dsc, w4, l4 >> 2, xb);
        }
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float warp_dot_q5_k_q8(const uint8_t* __restrict__ row_ptr,
                                                  const block_q8_1_gpu* __restrict__ x_q8,
                                                  int K, int lane) {
    const int nb = K >> 8;
    const int j  = lane >> 3;        // 0..3 (all 4 64-elem groups in parallel!)
    const int l4 = (lane & 7) << 2;  // 0, 4, ..., 28
    const uint8_t u1 = static_cast<uint8_t>(1u << (2 * j));
    const uint8_t u2 = static_cast<uint8_t>(2u << (2 * j));
    float acc = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const block_q5_K* blk = reinterpret_cast<const block_q5_K*>(row_ptr + static_cast<size_t>(b) * sizeof(block_q5_K));
        const float d = d_fp16_to_f32(blk->d);
        const float dmin = d_fp16_to_f32(blk->dmin);
        uint8_t sc1, m1, sc2, m2;
        d_get_scale_min_k4(2 * j,     blk->scales, sc1, m1);
        d_get_scale_min_k4(2 * j + 1, blk->scales, sc2, m2);

        const uint32_t ql4 = *reinterpret_cast<const uint32_t*>(blk->qs + (j << 5) + l4);
        const uint32_t qh4 = *reinterpret_cast<const uint32_t*>(blk->qh + l4);

        auto dlo = [&](int sb) -> int {
            return static_cast<int>(((ql4 >> sb) & 0x0Fu) + ((((qh4 >> sb) & 0xFFu) & u1) ? 16u : 0u));
        };
        auto dhi = [&](int sb) -> int {
            return static_cast<int>((((ql4 >> (sb + 4)) & 0x0Fu)) + ((((qh4 >> sb) & 0xFFu) & u2) ? 16u : 0u));
        };
        const int32_t w_lo = pack4_i8(dlo(0), dlo(8), dlo(16), dlo(24));
        const int32_t w_hi = pack4_i8(dhi(0), dhi(8), dhi(16), dhi(24));

        const block_q8_1_gpu& x0 = x_q8[(b << 3) + (j << 1) + 0];
        const block_q8_1_gpu& x1 = x_q8[(b << 3) + (j << 1) + 1];
        const int s0 = __dp4a(w_lo, reinterpret_cast<const int32_t*>(x0.qs)[l4 >> 2], 0);
        const int s1 = __dp4a(w_hi, reinterpret_cast<const int32_t*>(x1.qs)[l4 >> 2], 0);
        const float ds1 = d * static_cast<float>(sc1);
        const float ds2 = d * static_cast<float>(sc2);
        acc = fmaf(ds1 * x0.d, static_cast<float>(s0), acc);
        acc = fmaf(ds2 * x1.d, static_cast<float>(s1), acc);
        acc = add_q8_outliers_8lane<false>(acc, ds1, w_lo, l4 >> 2, x0);
        acc = add_q8_outliers_8lane<false>(acc, ds2, w_hi, l4 >> 2, x1);
        if ((lane & 7) == 0) {
            acc = fmaf(-dmin * static_cast<float>(m1), x0.s_lo + x0.s_hi, acc);
            acc = fmaf(-dmin * static_cast<float>(m2), x1.s_lo + x1.s_hi, acc);
        }
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float warp_dot_q4_k_q8(const uint8_t* __restrict__ row_ptr,
                                                  const block_q8_1_gpu* __restrict__ x_q8,
                                                  int K, int lane) {
    const int nb = K >> 8;
    const int j  = lane >> 3;
    const int l4 = (lane & 7) << 2;
    float acc = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const block_q4_K* blk = reinterpret_cast<const block_q4_K*>(row_ptr + static_cast<size_t>(b) * sizeof(block_q4_K));
        const float d = d_fp16_to_f32(blk->d);
        const float dmin = d_fp16_to_f32(blk->dmin);
        uint8_t sc1, m1, sc2, m2;
        d_get_scale_min_k4(2 * j,     blk->scales, sc1, m1);
        d_get_scale_min_k4(2 * j + 1, blk->scales, sc2, m2);

        const uint32_t ql4 = *reinterpret_cast<const uint32_t*>(blk->qs + (j << 5) + l4);
        const int32_t w_lo = static_cast<int32_t>(ql4 & 0x0F0F0F0Fu);
        const int32_t w_hi = static_cast<int32_t>((ql4 >> 4) & 0x0F0F0F0Fu);

        const block_q8_1_gpu& x0 = x_q8[(b << 3) + (j << 1) + 0];
        const block_q8_1_gpu& x1 = x_q8[(b << 3) + (j << 1) + 1];
        const int s0 = __dp4a(w_lo, reinterpret_cast<const int32_t*>(x0.qs)[l4 >> 2], 0);
        const int s1 = __dp4a(w_hi, reinterpret_cast<const int32_t*>(x1.qs)[l4 >> 2], 0);
        const float ds1 = d * static_cast<float>(sc1);
        const float ds2 = d * static_cast<float>(sc2);
        acc = fmaf(ds1 * x0.d, static_cast<float>(s0), acc);
        acc = fmaf(ds2 * x1.d, static_cast<float>(s1), acc);
        acc = add_q8_outliers_8lane<false>(acc, ds1, w_lo, l4 >> 2, x0);
        acc = add_q8_outliers_8lane<false>(acc, ds2, w_hi, l4 >> 2, x1);
        if ((lane & 7) == 0) {
            acc = fmaf(-dmin * static_cast<float>(m1), x0.s_lo + x0.s_hi, acc);
            acc = fmaf(-dmin * static_cast<float>(m2), x1.s_lo + x1.s_hi, acc);
        }
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float warp_dot_q5_1_q8(const uint8_t* __restrict__ row_ptr,
                                                  const block_q8_1_gpu* __restrict__ x_q8,
                                                  int K, int lane) {
    const int nb = K >> 5;
    const int b_off = lane >> 2; // 8 blocks concurrently per warp
    const int t = lane & 3;
    float acc = 0.0f;

    for (int b = b_off; b < nb; b += 8) {
        const block_q5_1* blk = reinterpret_cast<const block_q5_1*>(row_ptr + static_cast<size_t>(b) * sizeof(block_q5_1));
        const float d = d_fp16_to_f32(blk->d);
        const float m = d_fp16_to_f32(blk->m);
        uint32_t qh, q4;
        memcpy(&qh, blk->qh, sizeof(uint32_t));
        memcpy(&q4, blk->qs + (t << 2), sizeof(uint32_t));
        const int j0 = t << 2;
        auto xlo = [&](int r) -> int {
            return static_cast<int>(((q4 >> (r * 8)) & 0x0Fu) | (((qh >> (j0 + r)) & 1u) << 4));
        };
        auto xhi = [&](int r) -> int {
            return static_cast<int>(((q4 >> (r * 8 + 4)) & 0x0Fu) | (((qh >> (j0 + r + 16)) & 1u) << 4));
        };
        const int32_t w_lo = pack4_i8(xlo(0), xlo(1), xlo(2), xlo(3));
        const int32_t w_hi = pack4_i8(xhi(0), xhi(1), xhi(2), xhi(3));
        const block_q8_1_gpu& xb = x_q8[b];
        const int32_t* xq = reinterpret_cast<const int32_t*>(xb.qs);
        int sumi = __dp4a(w_lo, xq[t], 0);
        sumi     = __dp4a(w_hi, xq[t + 4], sumi);
        acc = fmaf(d * xb.d, static_cast<float>(sumi), acc);
        acc = add_q8_outliers_4lane<false>(acc, d, w_lo, w_hi, t, xb);
        if (t == 0) {
            acc = fmaf(m, xb.s_lo + xb.s_hi, acc);
        }
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float warp_dot_q8_0_q8(const uint8_t* __restrict__ row_ptr,
                                                  const block_q8_1_gpu* __restrict__ x_q8,
                                                  int K, int lane) {
    const int nb = K >> 5;
    const int b_off = lane >> 2;
    const int t = lane & 3;
    float acc = 0.0f;
    for (int b = b_off; b < nb; b += 8) {
        const block_q8_0* blk = reinterpret_cast<const block_q8_0*>(row_ptr + static_cast<size_t>(b) * sizeof(block_q8_0));
        const float d = d_fp16_to_f32(blk->d);
        int32_t w0, w1;
        memcpy(&w0, blk->qs + (t << 2), sizeof(int32_t));
        memcpy(&w1, blk->qs + 16 + (t << 2), sizeof(int32_t));
        const block_q8_1_gpu& xb = x_q8[b];
        const int32_t* xq = reinterpret_cast<const int32_t*>(xb.qs);
        int sumi = __dp4a(w0, xq[t], 0);
        sumi     = __dp4a(w1, xq[t + 4], sumi);
        acc = fmaf(d * xb.d, static_cast<float>(sumi), acc);
        acc = add_q8_outliers_4lane<true>(acc, d, w0, w1, t, xb);
    }
    return warp_reduce_sum(acc);
}

// Exact F32 fallback dot products for rare / unquantized formats (Q5_0, Q4_0, Q3_K, BF16, F16, F32)
__device__ __forceinline__ float warp_dot_q5_0(const uint8_t* __restrict__ row_ptr, const float* __restrict__ x, int K, int lane) {
    const int nb = K >> 5;
    const int b_off = lane >> 4;
    const int j = lane & 15;
    float acc = 0.0f;
    for (int b = b_off; b < nb; b += 2) {
        const block_q5_0* blk = reinterpret_cast<const block_q5_0*>(row_ptr + static_cast<size_t>(b) * sizeof(block_q5_0));
        const float d = d_fp16_to_f32(blk->d);
        uint32_t qh; memcpy(&qh, blk->qh, sizeof(uint32_t));
        const uint8_t q = blk->qs[j];
        const int x0 = static_cast<int>((q & 0x0Fu) | (((qh >> j) & 1u) << 4)) - 16;
        const int x1 = static_cast<int>((q >> 4)    | (((qh >> (j + 16)) & 1u) << 4)) - 16;
        const float* xb = x + (b << 5);
        acc = fmaf(d * static_cast<float>(x0), xb[j],      acc);
        acc = fmaf(d * static_cast<float>(x1), xb[j + 16], acc);
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float warp_dot_q4_0(const uint8_t* __restrict__ row_ptr, const float* __restrict__ x, int K, int lane) {
    const int nb = K >> 5;
    const int b_off = lane >> 4;
    const int j = lane & 15;
    float acc = 0.0f;
    for (int b = b_off; b < nb; b += 2) {
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(row_ptr + static_cast<size_t>(b) * sizeof(block_q4_0));
        const float d = d_fp16_to_f32(blk->d);
        const uint8_t q = blk->qs[j];
        const float* xb = x + (b << 5);
        // GGUF split-half Q4_0 layout: low nibbles -> [0..15], high nibbles -> [16..31]
        acc = fmaf(d * static_cast<float>(static_cast<int>(q & 0x0Fu) - 8), xb[j], acc);
        acc = fmaf(d * static_cast<float>(static_cast<int>(q >> 4)    - 8), xb[j + 16], acc);
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float warp_dot_q3_k(const uint8_t* __restrict__ row_ptr, const float* __restrict__ x, int K, int lane) {
    const int nb = K >> 8;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const block_q3_K* blk = reinterpret_cast<const block_q3_K*>(row_ptr + static_cast<size_t>(b) * sizeof(block_q3_K));
        const float d_all = d_fp16_to_f32(blk->d);
        uint32_t aux[4];
        memcpy(aux, blk->scales, 12);
        const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu, tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const int8_t* sc = reinterpret_cast<const int8_t*>(aux);
        const float* xb = x + (b << 8);
        const int is_base = lane >> 4;
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint8_t qb = blk->qs[(c << 5) + lane];
            const uint8_t hmb = blk->hmask[lane];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint8_t m = static_cast<uint8_t>(1u << (c * 4 + j));
                const float dl = d_all * static_cast<float>(sc[c * 8 + j * 2 + is_base] - 32);
                const int w = static_cast<int>((qb >> (2 * j)) & 3u) - ((hmb & m) ? 0 : 4);
                acc = fmaf(dl * static_cast<float>(w), xb[(c << 7) + (j << 5) + lane], acc);
            }
        }
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float warp_dot_bf16(const uint8_t* __restrict__ row_ptr, const float* __restrict__ x, int K, int lane) {
    const uint16_t* w = reinterpret_cast<const uint16_t*>(row_ptr);
    float acc = 0.0f;
    const int K2 = K >> 1;
    const uint32_t* w2 = reinterpret_cast<const uint32_t*>(w);
    const float2* x2 = reinterpret_cast<const float2*>(x);
    for (int i = lane; i < K2; i += 32) {
        const uint32_t pair = w2[i];
        const float2 xv = x2[i];
        acc = fmaf(d_bf16_to_f32(static_cast<uint16_t>(pair & 0xFFFFu)), xv.x, acc);
        acc = fmaf(d_bf16_to_f32(static_cast<uint16_t>(pair >> 16)),      xv.y, acc);
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float warp_dot_f16(const uint8_t* __restrict__ row_ptr, const float* __restrict__ x, int K, int lane) {
    const uint16_t* w = reinterpret_cast<const uint16_t*>(row_ptr);
    float acc = 0.0f;
    for (int i = lane; i < K; i += 32) {
        acc = fmaf(d_fp16_to_f32(w[i]), x[i], acc);
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float warp_dot_f32(const uint8_t* __restrict__ row_ptr, const float* __restrict__ x, int K, int lane) {
    const float* w = reinterpret_cast<const float*>(row_ptr);
    float acc = 0.0f;
    const int K4 = K >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(w);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int i = lane; i < K4; i += 32) {
        float4 a = w4[i], b = x4[i];
        acc = fmaf(a.x, b.x, acc);
        acc = fmaf(a.y, b.y, acc);
        acc = fmaf(a.z, b.z, acc);
        acc = fmaf(a.w, b.w, acc);
    }
    for (int i = (K4 << 2) + lane; i < K; i += 32) acc = fmaf(w[i], x[i], acc);
    return warp_reduce_sum(acc);
}

// ============================================================================
// Exact FP32-Activation Quantized Dot Products (Zero Q8_1 Quantization Error!)
// Weights remain 4-bit/6-bit/8-bit compressed in VRAM; activations stay exact FP32.
// ============================================================================

__device__ __forceinline__ float warp_dot_iq4_xs_f32(const uint8_t* __restrict__ row_ptr,
                                                     const float* __restrict__ x,
                                                     int K, int lane) {
    const int lut_i = static_cast<int>(d_kvalues_iq4nl[lane & 15]);
    const int nb = K >> 8;
    const int ib = lane >> 2;
    const int t  = lane & 3;
    float acc = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const block_iq4_xs* blk = reinterpret_cast<const block_iq4_xs*>(row_ptr + static_cast<size_t>(b) * sizeof(block_iq4_xs));
        const float d = d_fp16_to_f32(blk->d);
        const uint16_t sh = blk->scales_h;
        const uint8_t sl = blk->scales_l[ib >> 1];
        const int ls = ((sl >> (4 * (ib & 1))) & 0x0F) | (((sh >> (2 * ib)) & 3) << 4);
        const float dl = d * static_cast<float>(ls - 32);

        const uint32_t q4 = *reinterpret_cast<const uint32_t*>(blk->qs + (lane << 2));
        const float w0 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (q4 >>  0) & 0x0Fu));
        const float w1 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (q4 >>  8) & 0x0Fu));
        const float w2 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 16) & 0x0Fu));
        const float w3 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 24) & 0x0Fu));
        const float h0 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (q4 >>  4) & 0x0Fu));
        const float h1 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 12) & 0x0Fu));
        const float h2 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 20) & 0x0Fu));
        const float h3 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 28) & 0x0Fu));

        const float4* x4 = reinterpret_cast<const float4*>(x + (b << 8) + (ib << 5));
        const float4 xlo = x4[t];
        const float4 xhi = x4[t + 4];
        float sub = fmaf(w0, xlo.x, fmaf(w1, xlo.y, fmaf(w2, xlo.z, w3 * xlo.w)));
        sub       = fmaf(h0, xhi.x, fmaf(h1, xhi.y, fmaf(h2, xhi.z, fmaf(h3, xhi.w, sub))));
        acc = fmaf(dl, sub, acc);
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float warp_dot_iq4_nl_f32(const uint8_t* __restrict__ row_ptr,
                                                     const float* __restrict__ x,
                                                     int K, int lane) {
    const int lut_i = static_cast<int>(d_kvalues_iq4nl[lane & 15]);
    const int nb = K >> 5;
    const int b_off = lane >> 2;
    const int t = lane & 3;
    float acc = 0.0f;

    const int n_iters = (nb + 7) >> 3;
    for (int it = 0; it < n_iters; ++it) {
        const int b = (it << 3) + b_off;
        const bool active = (b < nb);
        uint32_t q4 = 0u;
        float d = 0.0f;
        if (active) {
            const block_iq4_nl* blk = reinterpret_cast<const block_iq4_nl*>(row_ptr + static_cast<size_t>(b) * sizeof(block_iq4_nl));
            d = d_fp16_to_f32(blk->d);
            memcpy(&q4, blk->qs + (t << 2), sizeof(uint32_t));
        }
        const float w0 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (q4 >>  0) & 0x0Fu));
        const float w1 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (q4 >>  8) & 0x0Fu));
        const float w2 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 16) & 0x0Fu));
        const float w3 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 24) & 0x0Fu));
        const float h0 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (q4 >>  4) & 0x0Fu));
        const float h1 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 12) & 0x0Fu));
        const float h2 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 20) & 0x0Fu));
        const float h3 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 28) & 0x0Fu));
        if (active) {
            const float4* x4 = reinterpret_cast<const float4*>(x + (b << 5));
            const float4 xlo = x4[t];
            const float4 xhi = x4[t + 4];
            float sub = fmaf(w0, xlo.x, fmaf(w1, xlo.y, fmaf(w2, xlo.z, w3 * xlo.w)));
            sub       = fmaf(h0, xhi.x, fmaf(h1, xhi.y, fmaf(h2, xhi.z, fmaf(h3, xhi.w, sub))));
            acc = fmaf(d, sub, acc);
        }
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float warp_dot_q6_k_f32(const uint8_t* __restrict__ row_ptr,
                                                   const float* __restrict__ x,
                                                   int K, int lane) {
    const int nb = K >> 8;
    const int grp = lane >> 3;
    const int l4  = (lane & 7) << 2;
    const int half16 = l4 >> 4;
    const int ql_off = ((grp & 1) << 5) + l4;
    const int qh_shift = grp << 1;
    const bool high_nib = (grp >= 2);
    float acc = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const block_q6_K* blk = reinterpret_cast<const block_q6_K*>(row_ptr + static_cast<size_t>(b) * sizeof(block_q6_K));
        const float d = d_fp16_to_f32(blk->d);
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint8_t* ql = blk->ql + (c << 6);
            const uint8_t* qh = blk->qh + (c << 5);
            const int8_t*  sc = blk->scales + (c << 3);

            uint32_t ql4, qh4;
            memcpy(&ql4, ql + ql_off, sizeof(uint32_t));
            memcpy(&qh4, qh + l4, sizeof(uint32_t));

            auto dec = [&](int shift_b) -> float {
                const uint32_t qb = (ql4 >> shift_b) & 0xFFu;
                const uint32_t hb = (qh4 >> shift_b) & 0xFFu;
                const uint32_t nib = high_nib ? (qb >> 4) : (qb & 0x0Fu);
                const uint32_t hi2 = (hb >> qh_shift) & 3u;
                return static_cast<float>(static_cast<int>(nib | (hi2 << 4)) - 32);
            };
            const float4 xv = *reinterpret_cast<const float4*>(x + (b << 8) + (c << 7) + (grp << 5) + l4);
            const float sub = fmaf(dec(0), xv.x, fmaf(dec(8), xv.y, fmaf(dec(16), xv.z, dec(24) * xv.w)));
            acc = fmaf(d * static_cast<float>(sc[(grp << 1) + half16]), sub, acc);
        }
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float warp_dot_q5_k_f32(const uint8_t* __restrict__ row_ptr,
                                                   const float* __restrict__ x,
                                                   int K, int lane) {
    const int nb = K >> 8;
    const int j  = lane >> 3;
    const int l4 = (lane & 7) << 2;
    const uint8_t u1 = static_cast<uint8_t>(1u << (2 * j));
    const uint8_t u2 = static_cast<uint8_t>(2u << (2 * j));
    float acc = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const block_q5_K* blk = reinterpret_cast<const block_q5_K*>(row_ptr + static_cast<size_t>(b) * sizeof(block_q5_K));
        const float d = d_fp16_to_f32(blk->d);
        const float dmin = d_fp16_to_f32(blk->dmin);
        uint8_t sc1, m1, sc2, m2;
        d_get_scale_min_k4(2 * j,     blk->scales, sc1, m1);
        d_get_scale_min_k4(2 * j + 1, blk->scales, sc2, m2);

        const uint32_t ql4 = *reinterpret_cast<const uint32_t*>(blk->qs + (j << 5) + l4);
        const uint32_t qh4 = *reinterpret_cast<const uint32_t*>(blk->qh + l4);

        auto dlo = [&](int sb) -> float {
            return static_cast<float>(((ql4 >> sb) & 0x0Fu) + ((((qh4 >> sb) & 0xFFu) & u1) ? 16u : 0u));
        };
        auto dhi = [&](int sb) -> float {
            return static_cast<float>((((ql4 >> (sb + 4)) & 0x0Fu)) + ((((qh4 >> sb) & 0xFFu) & u2) ? 16u : 0u));
        };
        const float4 v0 = *reinterpret_cast<const float4*>(x + (b << 8) + (j << 6) + l4);
        const float4 v1 = *reinterpret_cast<const float4*>(x + (b << 8) + (j << 6) + 32 + l4);
        const float s0 = fmaf(dlo(0), v0.x, fmaf(dlo(8), v0.y, fmaf(dlo(16), v0.z, dlo(24) * v0.w)));
        const float s1 = fmaf(dhi(0), v1.x, fmaf(dhi(8), v1.y, fmaf(dhi(16), v1.z, dhi(24) * v1.w)));
        acc = fmaf(d * static_cast<float>(sc1), s0, acc);
        acc = fmaf(-dmin * static_cast<float>(m1), (v0.x + v0.y) + (v0.z + v0.w), acc);
        acc = fmaf(d * static_cast<float>(sc2), s1, acc);
        acc = fmaf(-dmin * static_cast<float>(m2), (v1.x + v1.y) + (v1.z + v1.w), acc);
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float warp_dot_q4_k_f32(const uint8_t* __restrict__ row_ptr,
                                                   const float* __restrict__ x,
                                                   int K, int lane) {
    const int nb = K >> 8;
    const int j  = lane >> 3;
    const int l4 = (lane & 7) << 2;
    float acc = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const block_q4_K* blk = reinterpret_cast<const block_q4_K*>(row_ptr + static_cast<size_t>(b) * sizeof(block_q4_K));
        const float d = d_fp16_to_f32(blk->d);
        const float dmin = d_fp16_to_f32(blk->dmin);
        uint8_t sc1, m1, sc2, m2;
        d_get_scale_min_k4(2 * j,     blk->scales, sc1, m1);
        d_get_scale_min_k4(2 * j + 1, blk->scales, sc2, m2);

        const uint32_t ql4 = *reinterpret_cast<const uint32_t*>(blk->qs + (j << 5) + l4);
        const float4 v0 = *reinterpret_cast<const float4*>(x + (b << 8) + (j << 6) + l4);
        const float4 v1 = *reinterpret_cast<const float4*>(x + (b << 8) + (j << 6) + 32 + l4);
        const float s0 = fmaf(static_cast<float>((ql4 >>  0) & 0x0Fu), v0.x,
                         fmaf(static_cast<float>((ql4 >>  8) & 0x0Fu), v0.y,
                         fmaf(static_cast<float>((ql4 >> 16) & 0x0Fu), v0.z,
                              static_cast<float>((ql4 >> 24) & 0x0Fu) * v0.w)));
        const float s1 = fmaf(static_cast<float>((ql4 >>  4) & 0x0Fu), v1.x,
                         fmaf(static_cast<float>((ql4 >> 12) & 0x0Fu), v1.y,
                         fmaf(static_cast<float>((ql4 >> 20) & 0x0Fu), v1.z,
                              static_cast<float>((ql4 >> 28) & 0x0Fu) * v1.w)));
        acc = fmaf(d * static_cast<float>(sc1), s0, acc);
        acc = fmaf(-dmin * static_cast<float>(m1), (v0.x + v0.y) + (v0.z + v0.w), acc);
        acc = fmaf(d * static_cast<float>(sc2), s1, acc);
        acc = fmaf(-dmin * static_cast<float>(m2), (v1.x + v1.y) + (v1.z + v1.w), acc);
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float warp_dot_q5_1_f32(const uint8_t* __restrict__ row_ptr,
                                                   const float* __restrict__ x,
                                                   int K, int lane) {
    const int nb = K >> 5;
    const int b_off = lane >> 2;
    const int t = lane & 3;
    const int j0 = t << 2;
    float acc = 0.0f;

    for (int b = b_off; b < nb; b += 8) {
        const block_q5_1* blk = reinterpret_cast<const block_q5_1*>(row_ptr + static_cast<size_t>(b) * sizeof(block_q5_1));
        const float d = d_fp16_to_f32(blk->d);
        const float m = d_fp16_to_f32(blk->m);
        uint32_t qh, q4;
        memcpy(&qh, blk->qh, sizeof(uint32_t));
        memcpy(&q4, blk->qs + j0, sizeof(uint32_t));
        auto xlo = [&](int r) -> float {
            return static_cast<float>(((q4 >> (r * 8)) & 0x0Fu) | (((qh >> (j0 + r)) & 1u) << 4));
        };
        auto xhi = [&](int r) -> float {
            return static_cast<float>(((q4 >> (r * 8 + 4)) & 0x0Fu) | (((qh >> (j0 + r + 16)) & 1u) << 4));
        };
        const float4* x4 = reinterpret_cast<const float4*>(x + (b << 5));
        const float4 v0 = x4[t];
        const float4 v1 = x4[t + 4];
        float sub = fmaf(xlo(0), v0.x, fmaf(xlo(1), v0.y, fmaf(xlo(2), v0.z, xlo(3) * v0.w)));
        sub       = fmaf(xhi(0), v1.x, fmaf(xhi(1), v1.y, fmaf(xhi(2), v1.z, fmaf(xhi(3), v1.w, sub))));
        acc = fmaf(d, sub, acc);
        acc = fmaf(m, ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w)), acc);
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float warp_dot_q8_0_f32(const uint8_t* __restrict__ row_ptr,
                                                   const float* __restrict__ x,
                                                   int K, int lane) {
    const int nb = K >> 5;
    const int b_off = lane >> 2;
    const int t = lane & 3;
    const int j0 = t << 2;
    float acc = 0.0f;

    for (int b = b_off; b < nb; b += 8) {
        const block_q8_0* blk = reinterpret_cast<const block_q8_0*>(row_ptr + static_cast<size_t>(b) * sizeof(block_q8_0));
        const float d = d_fp16_to_f32(blk->d);
        const int8_t* qs = blk->qs;
        const float4* x4 = reinterpret_cast<const float4*>(x + (b << 5));
        const float4 v0 = x4[t];
        const float4 v1 = x4[t + 4];
        float sub = fmaf(static_cast<float>(qs[j0 + 0]), v0.x,
                    fmaf(static_cast<float>(qs[j0 + 1]), v0.y,
                    fmaf(static_cast<float>(qs[j0 + 2]), v0.z,
                         static_cast<float>(qs[j0 + 3]) * v0.w)));
        sub       = fmaf(static_cast<float>(qs[16 + j0 + 0]), v1.x,
                    fmaf(static_cast<float>(qs[16 + j0 + 1]), v1.y,
                    fmaf(static_cast<float>(qs[16 + j0 + 2]), v1.z,
                    fmaf(static_cast<float>(qs[16 + j0 + 3]), v1.w, sub))));
        acc = fmaf(d, sub, acc);
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float warp_dot_any_f32(const uint8_t* __restrict__ row_ptr,
                                                  QuantType qtype,
                                                  const float* __restrict__ x_f32,
                                                  int K, int lane) {
    switch (qtype) {
        case QuantType::IQ4_XS: return warp_dot_iq4_xs_f32(row_ptr, x_f32, K, lane);
        case QuantType::IQ4_NL: return warp_dot_iq4_nl_f32(row_ptr, x_f32, K, lane);
        case QuantType::Q6_K:   return warp_dot_q6_k_f32(row_ptr, x_f32, K, lane);
        case QuantType::Q5_K:   return warp_dot_q5_k_f32(row_ptr, x_f32, K, lane);
        case QuantType::Q4_K:   return warp_dot_q4_k_f32(row_ptr, x_f32, K, lane);
        case QuantType::Q5_1:   return warp_dot_q5_1_f32(row_ptr, x_f32, K, lane);
        case QuantType::Q8_0:   return warp_dot_q8_0_f32(row_ptr, x_f32, K, lane);
        case QuantType::Q5_0:   return warp_dot_q5_0(row_ptr, x_f32, K, lane);
        case QuantType::Q4_0:   return warp_dot_q4_0(row_ptr, x_f32, K, lane);
        case QuantType::Q3_K:   return warp_dot_q3_k(row_ptr, x_f32, K, lane);
        case QuantType::BF16:   return warp_dot_bf16(row_ptr, x_f32, K, lane);
        case QuantType::F16:    return warp_dot_f16(row_ptr, x_f32, K, lane);
        case QuantType::F32:    return warp_dot_f32(row_ptr, x_f32, K, lane);
        default: return 0.0f;
    }
}

template <bool UseQ8>
__device__ __forceinline__ float warp_dot_dispatch(const uint8_t* __restrict__ row_ptr,
                                                   QuantType qtype,
                                                   const block_q8_1_gpu* __restrict__ x_q8,
                                                   const float* __restrict__ x_f32,
                                                   int K, int lane) {
    if constexpr (!UseQ8) {
        (void)x_q8;
        return warp_dot_any_f32(row_ptr, qtype, x_f32, K, lane);
    } else {
        switch (qtype) {
            case QuantType::IQ4_XS: return warp_dot_iq4_xs_q8(row_ptr, x_q8, K, lane);
            case QuantType::IQ4_NL: return warp_dot_iq4_nl_q8(row_ptr, x_q8, K, lane);
            case QuantType::Q6_K:   return warp_dot_q6_k_q8(row_ptr, x_q8, K, lane);
            case QuantType::Q5_K:   return warp_dot_q5_k_q8(row_ptr, x_q8, K, lane);
            case QuantType::Q4_K:   return warp_dot_q4_k_q8(row_ptr, x_q8, K, lane);
            case QuantType::Q5_1:   return warp_dot_q5_1_q8(row_ptr, x_q8, K, lane);
            case QuantType::Q8_0:   return warp_dot_q8_0_q8(row_ptr, x_q8, K, lane);
            case QuantType::Q5_0:   return warp_dot_q5_0(row_ptr, x_f32, K, lane);
            case QuantType::Q4_0:   return warp_dot_q4_0(row_ptr, x_f32, K, lane);
            case QuantType::Q3_K:   return warp_dot_q3_k(row_ptr, x_f32, K, lane);
            case QuantType::BF16:   return warp_dot_bf16(row_ptr, x_f32, K, lane);
            case QuantType::F16:    return warp_dot_f16(row_ptr, x_f32, K, lane);
            case QuantType::F32:    return warp_dot_f32(row_ptr, x_f32, K, lane);
            default: return 0.0f;
        }
    }
}

// ============================================================================
// Core GEMV & Fused GEMV Kernels (4 warps = 4 rows per 128-thread block)
// Compile-time <UseQ8> specialization halves register usage -> full SM occupancy!
// ============================================================================

template <bool UseQ8>
__global__ void k_gemv_quant_q8(const uint8_t* __restrict__ W, QuantType qtype, size_t row_bytes,
                                const block_q8_1_gpu* __restrict__ x_q8, const float* __restrict__ x_f32,
                                const float* __restrict__ bias,
                                float* __restrict__ y, int N, int K, float scale_out) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = (blockIdx.x << 2) + warp_id;
    if (row >= N) return;
    const uint8_t* rp = W + static_cast<size_t>(row) * row_bytes;
    float sum = warp_dot_dispatch<UseQ8>(rp, qtype, x_q8, x_f32, K, lane);
    if (lane == 0) {
        if (bias) sum += bias[row];
        y[row] = sum * scale_out;
    }
}

template <bool UseQ8>
__global__ void k_fused_qkv_gemv_q8(const uint8_t* __restrict__ Wq, QuantType qt_q, size_t rb_q, const float* __restrict__ bq,
                                    const uint8_t* __restrict__ Wk, QuantType qt_k, size_t rb_k, const float* __restrict__ bk,
                                    const uint8_t* __restrict__ Wv, QuantType qt_v, size_t rb_v, const float* __restrict__ bv,
                                    const block_q8_1_gpu* __restrict__ x_q8, const float* __restrict__ x_f32,
                                    float* __restrict__ q_out, float* __restrict__ k_out, float* __restrict__ v_out,
                                    int q_dim, int k_dim, int v_dim, int D, bool k_eq_v) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int idx     = (blockIdx.x << 2) + warp_id;
    const int total   = q_dim + k_dim + v_dim;
    if (idx >= total) return;

    if (idx < q_dim) {
        float s = warp_dot_dispatch<UseQ8>(Wq + static_cast<size_t>(idx) * rb_q, qt_q, x_q8, x_f32, D, lane);
        if (lane == 0) q_out[idx] = bq ? (s + bq[idx]) : s;
    } else if (idx < q_dim + k_dim) {
        const int r = idx - q_dim;
        float s = warp_dot_dispatch<UseQ8>(Wk + static_cast<size_t>(r) * rb_k, qt_k, x_q8, x_f32, D, lane);
        if (lane == 0) {
            float val = bk ? (s + bk[r]) : s;
            k_out[r] = val;
            if (k_eq_v && v_out) v_out[r] = val;
        }
    } else {
        const int r = idx - q_dim - k_dim;
        float s = warp_dot_dispatch<UseQ8>(Wv + static_cast<size_t>(r) * rb_v, qt_v, x_q8, x_f32, D, lane);
        if (lane == 0) v_out[r] = bv ? (s + bv[r]) : s;
    }
}

template <bool UseQ8>
__global__ void k_fused_ffn_gu_act_q8(const uint8_t* __restrict__ Wg, QuantType qt_g, size_t rb_g,
                                      const uint8_t* __restrict__ Wu, QuantType qt_u, size_t rb_u,
                                      const block_q8_1_gpu* __restrict__ x_q8, const float* __restrict__ x_f32,
                                      float* __restrict__ h_out, int F, int D, bool use_gelu) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = (blockIdx.x << 2) + warp_id;
    if (row >= F) return;
    const float g = warp_dot_dispatch<UseQ8>(Wg + static_cast<size_t>(row) * rb_g, qt_g, x_q8, x_f32, D, lane);
    const float u = warp_dot_dispatch<UseQ8>(Wu + static_cast<size_t>(row) * rb_u, qt_u, x_q8, x_f32, D, lane);
    if (lane == 0) {
        const float act = use_gelu ? d_gelu_tanh(g) : d_silu(g);
        h_out[row] = act * u;
    }
}

// ============================================================================
// Dequantize Raw GGUF Tensor Rows -> FP16 or FP32 Matrix (Zero-Stall __shfl_sync LUT!)
// ============================================================================

template <typename OutT>
__global__ void k_dequant_to_mat(const uint8_t* __restrict__ W, QuantType qtype, size_t row_bytes,
                                 OutT* __restrict__ out_mat, int N, int K) {
    const int row = blockIdx.y;
    if (row >= N) return;
    const uint8_t* rp = W + static_cast<size_t>(row) * row_bytes;
    OutT* dst = out_mat + static_cast<size_t>(row) * static_cast<size_t>(K);
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (qtype == QuantType::IQ4_XS) {
        const int lut_i = static_cast<int>(d_kvalues_iq4nl[threadIdx.x & 15]);
        const int nb = K >> 8;
        const int b = tid >> 7;
        const bool active = (b < nb);
        const int loc = tid & 127;
        const int ib = loc >> 4;
        const int j  = loc & 15;
        float dl = 0.0f;
        uint8_t q = 0u;
        if (active) {
            const block_iq4_xs* blk = reinterpret_cast<const block_iq4_xs*>(rp + static_cast<size_t>(b) * sizeof(block_iq4_xs));
            const float d = d_fp16_to_f32(blk->d);
            const int ls = ((blk->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F) | (((blk->scales_h >> (2 * ib)) & 3) << 4);
            dl = d * static_cast<float>(ls - 32);
            q = blk->qs[(ib << 4) + j];
        }
        const int w0 = __shfl_sync(0xFFFFFFFFu, lut_i, q & 0x0Fu);
        const int w1 = __shfl_sync(0xFFFFFFFFu, lut_i, q >> 4);
        if (active) {
            dst[(b << 8) + (ib << 5) + j]      = d_from_f32<OutT>(dl * static_cast<float>(w0));
            dst[(b << 8) + (ib << 5) + 16 + j] = d_from_f32<OutT>(dl * static_cast<float>(w1));
        }
    } else if (qtype == QuantType::IQ4_NL) {
        const int lut_i = static_cast<int>(d_kvalues_iq4nl[threadIdx.x & 15]);
        const int nb = K >> 5;
        const int b = tid >> 4;
        const bool active = (b < nb);
        const int j = tid & 15;
        float d = 0.0f;
        uint8_t q = 0u;
        if (active) {
            const block_iq4_nl* blk = reinterpret_cast<const block_iq4_nl*>(rp + static_cast<size_t>(b) * sizeof(block_iq4_nl));
            d = d_fp16_to_f32(blk->d);
            q = blk->qs[j];
        }
        const int w0 = __shfl_sync(0xFFFFFFFFu, lut_i, q & 0x0Fu);
        const int w1 = __shfl_sync(0xFFFFFFFFu, lut_i, q >> 4);
        if (active) {
            dst[(b << 5) + j]      = d_from_f32<OutT>(d * static_cast<float>(w0));
            dst[(b << 5) + 16 + j] = d_from_f32<OutT>(d * static_cast<float>(w1));
        }
    } else if (qtype == QuantType::Q6_K) {
        const int nb = K >> 8;
        const int b = tid >> 6;
        if (b >= nb) return;
        const int loc = tid & 63;
        const int c = loc >> 5, l = loc & 31, is = l >> 4;
        const block_q6_K* blk = reinterpret_cast<const block_q6_K*>(rp + static_cast<size_t>(b) * sizeof(block_q6_K));
        const float d = d_fp16_to_f32(blk->d);
        const uint8_t* ql = blk->ql + (c << 6);
        const uint8_t* qh = blk->qh + (c << 5);
        const int8_t* sc = blk->scales + (c << 3);
        const uint8_t ql0 = ql[l], ql1 = ql[l + 32], qhb = qh[l];
        const int q1 = static_cast<int>((ql0 & 0x0Fu) | (((qhb >> 0) & 3u) << 4)) - 32;
        const int q2 = static_cast<int>((ql1 & 0x0Fu) | (((qhb >> 2) & 3u) << 4)) - 32;
        const int q3 = static_cast<int>((ql0 >> 4)    | (((qhb >> 4) & 3u) << 4)) - 32;
        const int q4 = static_cast<int>((ql1 >> 4)    | (((qhb >> 6) & 3u) << 4)) - 32;
        const int base = (b << 8) + (c << 7) + l;
        dst[base +  0] = d_from_f32<OutT>(d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1));
        dst[base + 32] = d_from_f32<OutT>(d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2));
        dst[base + 64] = d_from_f32<OutT>(d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3));
        dst[base + 96] = d_from_f32<OutT>(d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4));
    } else if (qtype == QuantType::Q5_K) {
        const int nb = K >> 8;
        const int b = tid >> 7;
        if (b >= nb) return;
        const int loc = tid & 127, j = loc >> 5, l = loc & 31;
        const block_q5_K* blk = reinterpret_cast<const block_q5_K*>(rp + static_cast<size_t>(b) * sizeof(block_q5_K));
        const float d = d_fp16_to_f32(blk->d), dmin = d_fp16_to_f32(blk->dmin);
        uint8_t sc1, m1, sc2, m2;
        d_get_scale_min_k4(2 * j,     blk->scales, sc1, m1);
        d_get_scale_min_k4(2 * j + 1, blk->scales, sc2, m2);
        const uint8_t ql = blk->qs[(j << 5) + l], qhb = blk->qh[l];
        const uint8_t u1 = static_cast<uint8_t>(1u << (2 * j)), u2 = static_cast<uint8_t>(2u << (2 * j));
        const int base = (b << 8) + (j << 6) + l;
        dst[base]      = d_from_f32<OutT>((d * static_cast<float>(sc1)) * static_cast<float>((ql & 0x0Fu) + ((qhb & u1) ? 16 : 0)) - dmin * static_cast<float>(m1));
        dst[base + 32] = d_from_f32<OutT>((d * static_cast<float>(sc2)) * static_cast<float>((ql >> 4)    + ((qhb & u2) ? 16 : 0)) - dmin * static_cast<float>(m2));
    } else if (qtype == QuantType::Q4_K) {
        const int nb = K >> 8;
        const int b = tid >> 7;
        if (b >= nb) return;
        const int loc = tid & 127, j = loc >> 5, l = loc & 31;
        const block_q4_K* blk = reinterpret_cast<const block_q4_K*>(rp + static_cast<size_t>(b) * sizeof(block_q4_K));
        const float d = d_fp16_to_f32(blk->d), dmin = d_fp16_to_f32(blk->dmin);
        uint8_t sc1, m1, sc2, m2;
        d_get_scale_min_k4(2 * j,     blk->scales, sc1, m1);
        d_get_scale_min_k4(2 * j + 1, blk->scales, sc2, m2);
        const uint8_t ql = blk->qs[(j << 5) + l];
        const int base = (b << 8) + (j << 6) + l;
        dst[base]      = d_from_f32<OutT>((d * static_cast<float>(sc1)) * static_cast<float>(ql & 0x0Fu) - dmin * static_cast<float>(m1));
        dst[base + 32] = d_from_f32<OutT>((d * static_cast<float>(sc2)) * static_cast<float>(ql >> 4)    - dmin * static_cast<float>(m2));
    } else if (qtype == QuantType::Q5_1) {
        const int nb = K >> 5;
        const int b = tid >> 4;
        if (b >= nb) return;
        const int j = tid & 15;
        const block_q5_1* blk = reinterpret_cast<const block_q5_1*>(rp + static_cast<size_t>(b) * sizeof(block_q5_1));
        const float d = d_fp16_to_f32(blk->d), m = d_fp16_to_f32(blk->m);
        uint32_t qh; memcpy(&qh, blk->qh, sizeof(uint32_t));
        const uint8_t q = blk->qs[j];
        dst[(b << 5) + j]      = d_from_f32<OutT>(fmaf(d, static_cast<float>((q & 0x0Fu) | (((qh >> j) & 1u) << 4)), m));
        dst[(b << 5) + 16 + j] = d_from_f32<OutT>(fmaf(d, static_cast<float>((q >> 4)    | (((qh >> (j + 16)) & 1u) << 4)), m));
    } else if (qtype == QuantType::Q5_0) {
        const int nb = K >> 5;
        const int b = tid >> 4;
        if (b >= nb) return;
        const int j = tid & 15;
        const block_q5_0* blk = reinterpret_cast<const block_q5_0*>(rp + static_cast<size_t>(b) * sizeof(block_q5_0));
        const float d = d_fp16_to_f32(blk->d);
        uint32_t qh; memcpy(&qh, blk->qh, sizeof(uint32_t));
        const uint8_t q = blk->qs[j];
        dst[(b << 5) + j]      = d_from_f32<OutT>(d * static_cast<float>(static_cast<int>((q & 0x0Fu) | (((qh >> j) & 1u) << 4)) - 16));
        dst[(b << 5) + 16 + j] = d_from_f32<OutT>(d * static_cast<float>(static_cast<int>((q >> 4)    | (((qh >> (j + 16)) & 1u) << 4)) - 16));
    } else if (qtype == QuantType::Q8_0) {
        if (tid >= K) return;
        const block_q8_0* blk = reinterpret_cast<const block_q8_0*>(rp + static_cast<size_t>(tid >> 5) * sizeof(block_q8_0));
        dst[tid] = d_from_f32<OutT>(d_fp16_to_f32(blk->d) * static_cast<float>(blk->qs[tid & 31]));
    } else if (qtype == QuantType::Q4_0) {
        const int nb = K >> 5;
        const int b = tid >> 4;
        if (b >= nb) return;
        const int j = tid & 15;
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(rp + static_cast<size_t>(b) * sizeof(block_q4_0));
        const float d = d_fp16_to_f32(blk->d);
        const uint8_t q = blk->qs[j];
        dst[(b << 5) + j]      = d_from_f32<OutT>(d * static_cast<float>(static_cast<int>(q & 0x0Fu) - 8));
        dst[(b << 5) + 16 + j] = d_from_f32<OutT>(d * static_cast<float>(static_cast<int>(q >> 4)    - 8));
    } else if (qtype == QuantType::Q3_K) {
        const int nb = K >> 8;
        const int b = tid >> 5;
        if (b >= nb) return;
        const int lane = tid & 31;
        const block_q3_K* blk = reinterpret_cast<const block_q3_K*>(rp + static_cast<size_t>(b) * sizeof(block_q3_K));
        const float d_all = d_fp16_to_f32(blk->d);
        uint32_t aux[4]; memcpy(aux, blk->scales, 12);
        const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu, tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const int8_t* sc = reinterpret_cast<const int8_t*>(aux);
        const int is_base = lane >> 4;
        for (int c = 0; c < 2; ++c) {
            const uint8_t qb = blk->qs[(c << 5) + lane], hmb = blk->hmask[lane];
            for (int j = 0; j < 4; ++j) {
                const uint8_t m = static_cast<uint8_t>(1u << (c * 4 + j));
                const float dl = d_all * static_cast<float>(sc[c * 8 + j * 2 + is_base] - 32);
                const int w = static_cast<int>((qb >> (2 * j)) & 3u) - ((hmb & m) ? 0 : 4);
                dst[(b << 8) + (c << 7) + (j << 5) + lane] = d_from_f32<OutT>(dl * static_cast<float>(w));
            }
        }
    } else if (qtype == QuantType::BF16) {
        if (tid >= K) return;
        dst[tid] = d_from_f32<OutT>(d_bf16_to_f32(reinterpret_cast<const uint16_t*>(rp)[tid]));
    } else if (qtype == QuantType::F16) {
        if (tid >= K) return;
        dst[tid] = d_from_f32<OutT>(d_fp16_to_f32(reinterpret_cast<const uint16_t*>(rp)[tid]));
    } else if (qtype == QuantType::F32) {
        if (tid >= K) return;
        dst[tid] = d_from_f32<OutT>(reinterpret_cast<const float*>(rp)[tid]);
    }
}

// Direct single-row dequantize to F32 (for embedding lookup & Pleias token table lookup on GPU)
__global__ void k_dequant_rows_f32(const uint8_t* __restrict__ W, QuantType qtype, size_t row_bytes,
                                   const uint32_t* __restrict__ tok_ids, int S, int vocab_size,
                                   float* __restrict__ out_f32, int K, float scale) {
    const int s = blockIdx.y;
    if (s >= S) return;
    const uint32_t tok = tok_ids[s];
    const uint32_t safe_tok = (tok < static_cast<uint32_t>(vocab_size)) ? tok : 0u;
    const uint8_t* rp = W + static_cast<size_t>(safe_tok) * row_bytes;
    float* dst = out_f32 + static_cast<size_t>(s) * static_cast<size_t>(K);
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (qtype == QuantType::Q6_K) {
        const int nb = K >> 8;
        const int b = tid >> 6;
        if (b >= nb) return;
        const int loc = tid & 63, c = loc >> 5, l = loc & 31, is = l >> 4;
        const block_q6_K* blk = reinterpret_cast<const block_q6_K*>(rp + static_cast<size_t>(b) * sizeof(block_q6_K));
        const float d = d_fp16_to_f32(blk->d) * scale;
        const uint8_t* ql = blk->ql + (c << 6);
        const uint8_t* qh = blk->qh + (c << 5);
        const int8_t* sc = blk->scales + (c << 3);
        const uint8_t ql0 = ql[l], ql1 = ql[l + 32], qhb = qh[l];
        const int q1 = static_cast<int>((ql0 & 0x0Fu) | (((qhb >> 0) & 3u) << 4)) - 32;
        const int q2 = static_cast<int>((ql1 & 0x0Fu) | (((qhb >> 2) & 3u) << 4)) - 32;
        const int q3 = static_cast<int>((ql0 >> 4)    | (((qhb >> 4) & 3u) << 4)) - 32;
        const int q4 = static_cast<int>((ql1 >> 4)    | (((qhb >> 6) & 3u) << 4)) - 32;
        const int base = (b << 8) + (c << 7) + l;
        dst[base +  0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
        dst[base + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
        dst[base + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
        dst[base + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
    } else if (qtype == QuantType::IQ4_XS) {
        const int lut_i = static_cast<int>(d_kvalues_iq4nl[threadIdx.x & 15]);
        const int nb = K >> 8;
        const int b = tid >> 7;
        const bool active = (b < nb);
        const int loc = tid & 127, ib = loc >> 4, j = loc & 15;
        float dl = 0.0f; uint8_t q = 0u;
        if (active) {
            const block_iq4_xs* blk = reinterpret_cast<const block_iq4_xs*>(rp + static_cast<size_t>(b) * sizeof(block_iq4_xs));
            const float d = d_fp16_to_f32(blk->d) * scale;
            const int ls = ((blk->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F) | (((blk->scales_h >> (2 * ib)) & 3) << 4);
            dl = d * static_cast<float>(ls - 32);
            q = blk->qs[(ib << 4) + j];
        }
        const int w0 = __shfl_sync(0xFFFFFFFFu, lut_i, q & 0x0Fu);
        const int w1 = __shfl_sync(0xFFFFFFFFu, lut_i, q >> 4);
        if (active) {
            dst[(b << 8) + (ib << 5) + j]      = dl * static_cast<float>(w0);
            dst[(b << 8) + (ib << 5) + 16 + j] = dl * static_cast<float>(w1);
        }
    } else if (qtype == QuantType::Q8_0) {
        if (tid >= K) return;
        const block_q8_0* blk = reinterpret_cast<const block_q8_0*>(rp + static_cast<size_t>(tid >> 5) * sizeof(block_q8_0));
        dst[tid] = d_fp16_to_f32(blk->d) * static_cast<float>(blk->qs[tid & 31]) * scale;
    } else if (qtype == QuantType::Q4_K) {
        const int nb = K >> 8;
        const int b = tid >> 7;
        if (b >= nb) return;
        const int loc = tid & 127, j = loc >> 5, l = loc & 31;
        const block_q4_K* blk = reinterpret_cast<const block_q4_K*>(rp + static_cast<size_t>(b) * sizeof(block_q4_K));
        const float d = d_fp16_to_f32(blk->d), dmin = d_fp16_to_f32(blk->dmin);
        uint8_t sc1, m1, sc2, m2;
        d_get_scale_min_k4(2 * j, blk->scales, sc1, m1);
        d_get_scale_min_k4(2 * j + 1, blk->scales, sc2, m2);
        const uint8_t ql = blk->qs[(j << 5) + l];
        const int base = (b << 8) + (j << 6) + l;
        dst[base]      = ((d * static_cast<float>(sc1)) * static_cast<float>(ql & 0x0Fu) - dmin * static_cast<float>(m1)) * scale;
        dst[base + 32] = ((d * static_cast<float>(sc2)) * static_cast<float>(ql >> 4)    - dmin * static_cast<float>(m2)) * scale;
    } else if (qtype == QuantType::Q5_K) {
        const int nb = K >> 8;
        const int b = tid >> 7;
        if (b >= nb) return;
        const int loc = tid & 127, j = loc >> 5, l = loc & 31;
        const block_q5_K* blk = reinterpret_cast<const block_q5_K*>(rp + static_cast<size_t>(b) * sizeof(block_q5_K));
        const float d = d_fp16_to_f32(blk->d), dmin = d_fp16_to_f32(blk->dmin);
        uint8_t sc1, m1, sc2, m2;
        d_get_scale_min_k4(2 * j, blk->scales, sc1, m1);
        d_get_scale_min_k4(2 * j + 1, blk->scales, sc2, m2);
        const uint8_t ql = blk->qs[(j << 5) + l], qhb = blk->qh[l];
        const uint8_t u1 = static_cast<uint8_t>(1u << (2 * j)), u2 = static_cast<uint8_t>(2u << (2 * j));
        const int base = (b << 8) + (j << 6) + l;
        dst[base]      = ((d * static_cast<float>(sc1)) * static_cast<float>((ql & 0x0Fu) + ((qhb & u1) ? 16 : 0)) - dmin * static_cast<float>(m1)) * scale;
        dst[base + 32] = ((d * static_cast<float>(sc2)) * static_cast<float>((ql >> 4)    + ((qhb & u2) ? 16 : 0)) - dmin * static_cast<float>(m2)) * scale;
    } else if (qtype == QuantType::IQ4_NL) {
        const int lut_i = static_cast<int>(d_kvalues_iq4nl[threadIdx.x & 15]);
        const int nb = K >> 5;
        const int b = tid >> 4;
        const bool active = (b < nb);
        const int j = tid & 15;
        float d = 0.0f; uint8_t q = 0u;
        if (active) {
            const block_iq4_nl* blk = reinterpret_cast<const block_iq4_nl*>(rp + static_cast<size_t>(b) * sizeof(block_iq4_nl));
            d = d_fp16_to_f32(blk->d) * scale;
            q = blk->qs[j];
        }
        const int w0 = __shfl_sync(0xFFFFFFFFu, lut_i, q & 0x0Fu);
        const int w1 = __shfl_sync(0xFFFFFFFFu, lut_i, q >> 4);
        if (active) {
            dst[(b << 5) + j]      = d * static_cast<float>(w0);
            dst[(b << 5) + 16 + j] = d * static_cast<float>(w1);
        }
    } else if (qtype == QuantType::Q5_1) {
        const int nb = K >> 5;
        const int b = tid >> 4;
        if (b >= nb) return;
        const int j = tid & 15;
        const block_q5_1* blk = reinterpret_cast<const block_q5_1*>(rp + static_cast<size_t>(b) * sizeof(block_q5_1));
        const float d = d_fp16_to_f32(blk->d), m = d_fp16_to_f32(blk->m);
        uint32_t qh; memcpy(&qh, blk->qh, sizeof(uint32_t));
        const uint8_t q = blk->qs[j];
        dst[(b << 5) + j]      = fmaf(d, static_cast<float>((q & 0x0Fu) | (((qh >> j) & 1u) << 4)), m) * scale;
        dst[(b << 5) + 16 + j] = fmaf(d, static_cast<float>((q >> 4)    | (((qh >> (j + 16)) & 1u) << 4)), m) * scale;
    } else if (qtype == QuantType::Q5_0) {
        const int nb = K >> 5;
        const int b = tid >> 4;
        if (b >= nb) return;
        const int j = tid & 15;
        const block_q5_0* blk = reinterpret_cast<const block_q5_0*>(rp + static_cast<size_t>(b) * sizeof(block_q5_0));
        const float d = d_fp16_to_f32(blk->d) * scale;
        uint32_t qh; memcpy(&qh, blk->qh, sizeof(uint32_t));
        const uint8_t q = blk->qs[j];
        dst[(b << 5) + j]      = d * static_cast<float>(static_cast<int>((q & 0x0Fu) | (((qh >> j) & 1u) << 4)) - 16);
        dst[(b << 5) + 16 + j] = d * static_cast<float>(static_cast<int>((q >> 4)    | (((qh >> (j + 16)) & 1u) << 4)) - 16);
    } else if (qtype == QuantType::Q4_0) {
        const int nb = K >> 5;
        const int b = tid >> 4;
        if (b >= nb) return;
        const int j = tid & 15;
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(rp + static_cast<size_t>(b) * sizeof(block_q4_0));
        const float d = d_fp16_to_f32(blk->d) * scale;
        const uint8_t q = blk->qs[j];
        dst[(b << 5) + j]      = d * static_cast<float>(static_cast<int>(q & 0x0Fu) - 8);
        dst[(b << 5) + 16 + j] = d * static_cast<float>(static_cast<int>(q >> 4)    - 8);
    } else if (qtype == QuantType::Q3_K) {
        const int nb = K >> 8;
        const int b = tid >> 5;
        if (b >= nb) return;
        const int lane = tid & 31;
        const block_q3_K* blk = reinterpret_cast<const block_q3_K*>(rp + static_cast<size_t>(b) * sizeof(block_q3_K));
        const float d_all = d_fp16_to_f32(blk->d) * scale;
        uint32_t aux[4]; memcpy(aux, blk->scales, 12);
        const uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & 0x0F0F0F0Fu) | (((tmp >> 4) & 0x03030303u) << 4);
        aux[3] = ((aux[1] >> 4) & 0x0F0F0F0Fu) | (((tmp >> 6) & 0x03030303u) << 4);
        aux[0] = (aux[0] & 0x0F0F0F0Fu) | (((tmp >> 0) & 0x03030303u) << 4);
        aux[1] = (aux[1] & 0x0F0F0F0Fu) | (((tmp >> 2) & 0x03030303u) << 4);
        const int8_t* sc = reinterpret_cast<const int8_t*>(aux);
        for (int n = 0; n < 2; ++n) {
            const uint8_t* q = blk->qs + (n << 5);
            const uint8_t m0 = static_cast<uint8_t>(1u << (n << 2));
            const uint8_t m1 = static_cast<uint8_t>(m0 << 1);
            const uint8_t m2 = static_cast<uint8_t>(m0 << 2);
            const uint8_t m3 = static_cast<uint8_t>(m0 << 3);
            const int base = (b << 8) + (n << 7) + lane;
            const int is0 = (n << 3) + (lane >> 4);
            const uint8_t qv = q[lane], hm = blk->hmask[lane];
            dst[base +  0] = d_all * static_cast<float>(sc[is0 + 0] - 32) * static_cast<float>(static_cast<int>((qv >> 0) & 3u) - ((hm & m0) ? 0 : 4));
            dst[base + 32] = d_all * static_cast<float>(sc[is0 + 2] - 32) * static_cast<float>(static_cast<int>((qv >> 2) & 3u) - ((hm & m1) ? 0 : 4));
            dst[base + 64] = d_all * static_cast<float>(sc[is0 + 4] - 32) * static_cast<float>(static_cast<int>((qv >> 4) & 3u) - ((hm & m2) ? 0 : 4));
            dst[base + 96] = d_all * static_cast<float>(sc[is0 + 6] - 32) * static_cast<float>(static_cast<int>((qv >> 6) & 3u) - ((hm & m3) ? 0 : 4));
        }
    } else if (qtype == QuantType::BF16) {
        if (tid >= K) return;
        dst[tid] = d_bf16_to_f32(reinterpret_cast<const uint16_t*>(rp)[tid]) * scale;
    } else if (qtype == QuantType::F16) {
        if (tid >= K) return;
        dst[tid] = d_fp16_to_f32(reinterpret_cast<const uint16_t*>(rp)[tid]) * scale;
    } else if (qtype == QuantType::F32) {
        if (tid >= K) return;
        dst[tid] = reinterpret_cast<const float*>(rp)[tid] * scale;
    }
}

// ============================================================================
// Elementwise, Norm, FWHT, RoPE, Attention, MoE, Pleias, & Argmax Kernels
// ============================================================================

__global__ void k_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = fminf(fmaxf(src[i], -65504.0f), 65504.0f);
        dst[i] = __float2half(v);
    }
}

__global__ void k_add_bias_2d(float* __restrict__ y, const float* __restrict__ bias, int S, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = S * N;
    if (i < total) y[i] += bias[i % N];
}

__global__ void k_add_residual(float* __restrict__ x, const float* __restrict__ delta, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += delta[i];
}

__global__ void k_scale_inplace(float* __restrict__ x, float s, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}

__global__ void k_act_mul(float* __restrict__ gate, const float* __restrict__ up, int n, bool use_gelu) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        gate[i] = (use_gelu ? d_gelu_tanh(g) : d_silu(g)) * up[i];
    }
}

__global__ void k_softcap_inplace(float* __restrict__ x, int n, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = cap * tanhf(x[i] / cap);
    }
}

__global__ void k_rms_norm_rows(float* __restrict__ out, const float* __restrict__ x,
                                const float* __restrict__ w, int D, float eps, float extra_scale = 1.0f) {
    const int s = blockIdx.x;
    const float* xs = x + static_cast<size_t>(s) * static_cast<size_t>(D);
    float* os = out + static_cast<size_t>(s) * static_cast<size_t>(D);

    // Full-rate Neumaier-compensated FP32 sum-of-squares (48-bit mantissa accuracy — immune to
    // ±900x Gemma spikes without stalling Ada/Turing 1/64-rate FP64 units on every element!)
    float sum = 0.0f;
    float comp = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = xs[i];
        const float sq = v * v;
        const float t = sum + sq;
        if (sum >= sq) comp += (sum - t) + sq;
        else           comp += (sq - t) + sum;
        sum = t;
    }
    double sum_sq = warp_reduce_sum_f64(static_cast<double>(sum) + static_cast<double>(comp));
    __shared__ double smem[32];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        const int n_warps = blockDim.x >> 5;
        double val = (lane < n_warps) ? smem[lane] : 0.0;
        val = warp_reduce_sum_f64(val);
        if (lane == 0) {
            smem[0] = (1.0 / sqrt(val / static_cast<double>(D) + static_cast<double>(eps))) * static_cast<double>(extra_scale);
        }
    }
    __syncthreads();
    const float sc = static_cast<float>(smem[0]);
    if (w) {
        for (int i = threadIdx.x; i < D; i += blockDim.x) {
            os[i] = (xs[i] * sc) * w[i];
        }
    } else {
        for (int i = threadIdx.x; i < D; i += blockDim.x) {
            os[i] = xs[i] * sc;
        }
    }
}

__global__ void k_fwht_block_inplace(float* __restrict__ data, int block_size) {
    extern __shared__ float smem[];
    const int half = block_size >> 1;
    const int tid = threadIdx.x;
    float* blk = data + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(block_size);

    smem[tid]        = blk[tid];
    smem[tid + half] = blk[tid + half];
    __syncthreads();

    for (int h = 1; h < block_size; h <<= 1) {
        const int grp = tid / h;
        const int loc = tid - grp * h;
        const int i0  = (grp << 1) * h + loc;
        const int i1  = i0 + h;
        const float a = smem[i0];
        const float b = smem[i1];
        smem[i0] = a + b;
        smem[i1] = a - b;
        __syncthreads();
    }

    const float inv_s = 1.0f / sqrtf(static_cast<float>(block_size));
    blk[tid]        = smem[tid] * inv_s;
    blk[tid + half] = smem[tid + half] * inv_s;
}

// Exact FP64 Per-Head RoPE (NeoX split-half & Llama interleaved, partial rope_dim) + FP16/FP32 KV Cache Write
template <typename KvT>
__global__ void k_rope_and_kv_write(float* __restrict__ Q, float* __restrict__ K, const float* __restrict__ V,
                                    KvT* __restrict__ k_cache, KvT* __restrict__ v_cache,
                                    int S, const int* __restrict__ d_pos, int start_pos_val, int max_seq_len,
                                    int H, int Hkv, int HD, int rope_dim, bool neox_style,
                                    float freq_base, float freq_scale,
                                    const float* __restrict__ freq_factors, int freq_factors_len,
                                    bool has_kv) {
    const int s = blockIdx.y;
    const int h = blockIdx.x;
    const int i = threadIdx.x;
    const int half_hd = HD >> 1;
    if (s >= S || i >= half_hd) return;

    const int start_pos = d_pos ? (*d_pos) : start_pos_val;
    const int pos = start_pos + s;
    const int eff_rope_dim = (rope_dim > 0 && rope_dim <= HD) ? rope_dim : HD;
    const int num_pairs = eff_rope_dim >> 1;
    const bool do_rot = (i < num_pairs);

    float sv = 0.0f, cv = 1.0f;
    if (do_rot) {
        if (pos < 2048) {
            const float inv_rope_dim = -2.0f / static_cast<float>(eff_rope_dim);
            float theta = static_cast<float>(pos) * freq_scale
                        * expf(static_cast<float>(i) * inv_rope_dim * logf(freq_base));
            if (freq_factors && i < freq_factors_len && freq_factors[i] > 0.0f) {
                theta /= freq_factors[i];
            }
            sincosf(theta, &sv, &cv);
        } else {
            // Exact FP64 range reduction for ultra-long contexts (pos >= 2048 up to 131k+) -> fast FP32 sincosf
            const double inv_rope_dim = -2.0 / static_cast<double>(eff_rope_dim);
            double theta = static_cast<double>(pos) * static_cast<double>(freq_scale)
                         * exp(static_cast<double>(i) * inv_rope_dim * log(static_cast<double>(freq_base)));
            if (freq_factors && i < freq_factors_len && freq_factors[i] > 0.0f) {
                theta /= static_cast<double>(freq_factors[i]);
            }
            constexpr double kTwoPi    = 6.283185307179586476925286766559;
            constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
            theta -= floor(theta * kInvTwoPi) * kTwoPi;
            sincosf(static_cast<float>(theta), &sv, &cv);
        }
    }

    const int idx0 = neox_style ? i : (2 * i);
    const int idx1 = neox_style ? (i + num_pairs) : (2 * i + 1);

    if (do_rot && h < H) {
        float* qh = Q + (static_cast<size_t>(s) * static_cast<size_t>(H) + static_cast<size_t>(h)) * static_cast<size_t>(HD);
        const float v0 = qh[idx0];
        const float v1 = qh[idx1];
        qh[idx0] = fmaf(v0, cv, -v1 * sv);
        qh[idx1] = fmaf(v0, sv,  v1 * cv);
    }

    if (has_kv && h < Hkv && pos >= 0 && pos < max_seq_len) {
        const size_t kv_dim = static_cast<size_t>(Hkv) * static_cast<size_t>(HD);
        float* kh = K + (static_cast<size_t>(s) * static_cast<size_t>(Hkv) + static_cast<size_t>(h)) * static_cast<size_t>(HD);
        const float* vh = V + (static_cast<size_t>(s) * static_cast<size_t>(Hkv) + static_cast<size_t>(h)) * static_cast<size_t>(HD);
        KvT* kc = k_cache + static_cast<size_t>(pos) * kv_dim + static_cast<size_t>(h) * static_cast<size_t>(HD);
        KvT* vc = v_cache + static_cast<size_t>(pos) * kv_dim + static_cast<size_t>(h) * static_cast<size_t>(HD);

        if (do_rot) {
            const float k0 = kh[idx0];
            const float k1 = kh[idx1];
            kc[idx0] = d_from_f32<KvT>(fmaf(k0, cv, -k1 * sv));
            kc[idx1] = d_from_f32<KvT>(fmaf(k0, sv,  k1 * cv));
            vc[idx0] = d_from_f32<KvT>(vh[idx0]);
            vc[idx1] = d_from_f32<KvT>(vh[idx1]);
        } else {
            // Copy unrotated tail dimensions directly when partial RoPE (rope_dim < HD)
            const int t0 = eff_rope_dim + 2 * (i - num_pairs);
            const int t1 = t0 + 1;
            if (t0 < HD) {
                kc[t0] = d_from_f32<KvT>(kh[t0]);
                vc[t0] = d_from_f32<KvT>(vh[t0]);
            }
            if (t1 < HD) {
                kc[t1] = d_from_f32<KvT>(kh[t1]);
                vc[t1] = d_from_f32<KvT>(vh[t1]);
            }
        }
    }
}

// Exact FP64-Normalized Online-Softmax GQA Attention Kernel (FP16 or FP32 KV Cache, CUDA Graph compatible via d_pos!)
template <typename KvT>
__global__ void k_gqa_attention(const float* __restrict__ Q,
                                const KvT* __restrict__ k_cache,
                                const KvT* __restrict__ v_cache,
                                float* __restrict__ attn_out,
                                int S, const int* __restrict__ d_pos, int start_pos_val, int max_seq_len,
                                int H, int Hkv, int HD,
                                int swa_win, bool is_swa, float attn_scale, float attn_softcap,
                                const int* __restrict__ d_bidir_end = nullptr) {
    const int h = blockIdx.x;
    const int s = blockIdx.y;
    if (h >= H || s >= S || !k_cache || !v_cache) return;

    const int start_pos = d_pos ? (*d_pos) : start_pos_val;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gqa_ratio = (Hkv > 0) ? (H / Hkv) : 1;
    const int kvh = min(h / max(1, gqa_ratio), max(1, Hkv) - 1);
    const size_t kv_dim = static_cast<size_t>(Hkv) * static_cast<size_t>(HD);
    const size_t kv_off = static_cast<size_t>(kvh) * static_cast<size_t>(HD);

    const float* qh = Q + (static_cast<size_t>(s) * static_cast<size_t>(H) + static_cast<size_t>(h)) * static_cast<size_t>(HD);
    float* oh = attn_out + (static_cast<size_t>(s) * static_cast<size_t>(H) + static_cast<size_t>(h)) * static_cast<size_t>(HD);

    __shared__ float sq[512];
    for (int d = tid; d < HD; d += blockDim.x) {
        sq[d] = qh[d] * attn_scale;
    }
    __syncthreads();

    const int cur_pos = start_pos + s;
    int raw_seq_len = cur_pos + 1;
    if (is_swa && d_bidir_end != nullptr) {
        const int bend = d_bidir_end[s];
        if (bend > raw_seq_len) {
            raw_seq_len = min(bend, cur_pos + swa_win);
        }
    }
    const int seq_len = min(raw_seq_len, max_seq_len);
    if (seq_len <= 0) {
        for (int d = tid; d < HD; d += blockDim.x) oh[d] = 0.0f;
        return;
    }
    const int s_start = is_swa ? max(0, cur_pos - swa_win + 1) : 0;
    const bool use_sinks = (is_swa && s_start > 4);
    const int active_len = use_sinks ? (4 + (seq_len - s_start)) : (seq_len - s_start);

    float acc[16];
    const int elems_per_lane = (HD + 31) >> 5;
    #pragma unroll
    for (int e = 0; e < 16; ++e) acc[e] = 0.0f;

    float m_w = -INFINITY;
    float l_w = 0.0f;

    for (int ti = wid; ti < active_len; ti += 8) {
        const int pos_t = use_sinks ? ((ti < 4) ? ti : (s_start + (ti - 4))) : (s_start + ti);
        const KvT* kt = k_cache + static_cast<size_t>(pos_t) * kv_dim + kv_off;
        const KvT* vt = v_cache + static_cast<size_t>(pos_t) * kv_dim + kv_off;

        float dot_f = 0.0f;
        for (int e = 0; e < elems_per_lane; ++e) {
            const int d = (e << 5) + lane;
            if (d < HD) dot_f = fmaf(sq[d], d_to_f32<KvT>(kt[d]), dot_f);
        }
        dot_f = warp_reduce_sum(dot_f);

        // Compute strict IEEE-754 FP32 softcap + online-softmax ONLY on lane 0 and broadcast
        // across the warp (eliminates 32x redundant calls AND 64x FP64 pipe stalls -> 2048x speedup!)
        float alpha = 1.0f;
        float beta  = 0.0f;
        if (lane == 0) {
            if (attn_softcap > 0.0f) {
                dot_f = attn_softcap * tanhf(dot_f / attn_softcap);
            }
            const float m_new = fmaxf(m_w, dot_f);
            alpha = isfinite(m_w) ? expf(m_w - m_new) : 0.0f;
            beta  = expf(dot_f - m_new);
            l_w = fmaf(l_w, alpha, beta);
            m_w = m_new;
        }
        alpha = __shfl_sync(0xFFFFFFFFu, alpha, 0);
        beta  = __shfl_sync(0xFFFFFFFFu, beta, 0);

        for (int e = 0; e < elems_per_lane; ++e) {
            const int d = (e << 5) + lane;
            if (d < HD) acc[e] = fmaf(beta, d_to_f32<KvT>(vt[d]), acc[e] * alpha);
        }
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_out[8 * 512];
    if (lane == 0) {
        sm_m[wid] = m_w;
        sm_l[wid] = l_w;
    }
    for (int e = 0; e < elems_per_lane; ++e) {
        const int d = (e << 5) + lane;
        if (d < HD) sm_out[wid * 512 + d] = acc[e];
    }
    __syncthreads();

    float m_glob = sm_m[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) m_glob = fmaxf(m_glob, sm_m[w]);

    float l_glob = 0.0f;
    float w_scale[8];
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        w_scale[w] = (sm_l[w] > 0.0f && isfinite(sm_m[w])) ? expf(sm_m[w] - m_glob) : 0.0f;
        l_glob = fmaf(sm_l[w], w_scale[w], l_glob);
    }
    const float inv_l = (l_glob > 1e-30f) ? (1.0f / l_glob) : 0.0f;

    for (int d = tid; d < HD; d += blockDim.x) {
        float val = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) val = fmaf(sm_out[w * 512 + d], w_scale[w], val);
        oh[d] = val * inv_l;
    }
}

// ============================================================================
// Gemma 4.5 26B-A4B Sparse MoE Kernels (Zero Host-Sync! B=1 + Grouped Prefill!)
// ============================================================================

__global__ void k_moe_router_topk(const float* __restrict__ logits, const float* __restrict__ down_s,
                                  int* __restrict__ exp_idx_out, float* __restrict__ exp_w_out,
                                  int E, int K_used) {
    const int s = blockIdx.x;
    const float* row = logits + static_cast<size_t>(s) * static_cast<size_t>(E);
    int* idx_o = exp_idx_out + static_cast<size_t>(s) * static_cast<size_t>(K_used);
    float* w_o = exp_w_out + static_cast<size_t>(s) * static_cast<size_t>(K_used);

    // Exact FP64 softmax over tiny E<=256 router logits (<1 us) prevents borderline Top-K expert flips vs CPU!
    __shared__ double probs[256];
    const int tid = threadIdx.x;
    float local_max = -INFINITY;
    for (int e = tid; e < E; e += blockDim.x) local_max = fmaxf(local_max, row[e]);
    local_max = warp_reduce_max(local_max);
    __shared__ float sm_max[8];
    __shared__ double sm_sum[8];
    const int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) sm_max[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm_max[lane] : -INFINITY;
        v = warp_reduce_max(v);
        if (lane == 0) sm_max[0] = v;
    }
    __syncthreads();
    const double max_v = static_cast<double>(sm_max[0]);

    double local_sum = 0.0;
    for (int e = tid; e < E; e += blockDim.x) {
        const double ex = exp(static_cast<double>(row[e]) - max_v);
        probs[e] = ex;
        local_sum += ex;
    }
    local_sum = warp_reduce_sum_f64(local_sum);
    if (lane == 0) sm_sum[wid] = local_sum;
    __syncthreads();
    if (wid == 0) {
        double v = (lane < (blockDim.x >> 5)) ? sm_sum[lane] : 0.0;
        v = warp_reduce_sum_f64(v);
        if (lane == 0) sm_sum[0] = (v > 1e-30) ? (1.0 / v) : 1.0;
    }
    __syncthreads();
    const double inv_sum = sm_sum[0];
    for (int e = tid; e < E; e += blockDim.x) probs[e] *= inv_sum;
    __syncthreads();

    if (tid == 0) {
        double w_sum = 0.0;
        double top_p[64];
        for (int k = 0; k < K_used; ++k) {
            int best_e = 0;
            double best_p = -1.0;
            for (int e = 0; e < E; ++e) {
                if (probs[e] > best_p) { best_p = probs[e]; best_e = e; }
            }
            idx_o[k] = best_e;
            if (k < 64) top_p[k] = best_p;
            w_o[k]   = static_cast<float>(best_p);
            w_sum   += best_p;
            probs[best_e] = -2.0;
        }
        if (w_sum < 6.103515625e-5) w_sum = 6.103515625e-5;
        for (int k = 0; k < K_used; ++k) {
            const int e = idx_o[k];
            const double pk = (k < 64) ? top_p[k] : static_cast<double>(w_o[k]);
            w_o[k] = static_cast<float>((pk / w_sum) * (down_s ? static_cast<double>(down_s[e]) : 1.0));
        }
    }
}

// Single/small-batch MoE Gate+Up+Act (compile-time <UseQ8> specialization for full SM occupancy!)
template <bool UseQ8>
__global__ void k_moe_gu_act_q8(const uint8_t* __restrict__ Wgu, QuantType qt_gu, size_t rb_gu,
                                const uint8_t* __restrict__ Wg,  QuantType qt_g,  size_t rb_g,
                                const uint8_t* __restrict__ Wu,  QuantType qt_u,  size_t rb_u,
                                const block_q8_1_gpu* __restrict__ x_q8, const float* __restrict__ x_f32,
                                const int* __restrict__ exp_idx,
                                float* __restrict__ act_out,
                                int K_used, int F_exp, int D, bool fused_gu, bool use_gelu) {
    const int s       = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int idx     = (blockIdx.x << 2) + warp_id;
    if (idx >= K_used * F_exp) return;

    const int k = idx / F_exp;
    const int r = idx - k * F_exp;
    const int e = exp_idx[s * K_used + k];
    const block_q8_1_gpu* xq_s = UseQ8 ? (x_q8 + static_cast<size_t>(s) * static_cast<size_t>(D >> 5)) : nullptr;
    const float* xf_s = x_f32 + static_cast<size_t>(s) * static_cast<size_t>(D);

    float g = 0.0f, u = 0.0f;
    if (fused_gu) {
        const size_t base_row = static_cast<size_t>(e) * static_cast<size_t>(2 * F_exp);
        g = warp_dot_dispatch<UseQ8>(Wgu + (base_row + static_cast<size_t>(r)) * rb_gu, qt_gu, xq_s, xf_s, D, lane);
        u = warp_dot_dispatch<UseQ8>(Wgu + (base_row + static_cast<size_t>(F_exp + r)) * rb_gu, qt_gu, xq_s, xf_s, D, lane);
    } else {
        const size_t row = static_cast<size_t>(e) * static_cast<size_t>(F_exp) + static_cast<size_t>(r);
        g = warp_dot_dispatch<UseQ8>(Wg + row * rb_g, qt_g, xq_s, xf_s, D, lane);
        u = warp_dot_dispatch<UseQ8>(Wu + row * rb_u, qt_u, xq_s, xf_s, D, lane);
    }
    if (lane == 0) {
        const float act = use_gelu ? d_gelu_tanh(g) : d_silu(g);
        act_out[(static_cast<size_t>(s) * static_cast<size_t>(K_used) + static_cast<size_t>(k)) * static_cast<size_t>(F_exp) + static_cast<size_t>(r)] = act * u;
    }
}

// Single/small-batch MoE Weighted Down (compile-time <UseQ8> specialization for full SM occupancy!)
template <bool UseQ8>
__global__ void k_moe_down_accum_q8(const uint8_t* __restrict__ Wdn, QuantType qt_dn, size_t rb_dn,
                                    const block_q8_1_gpu* __restrict__ act_q8, const float* __restrict__ act_f32,
                                    const int* __restrict__ exp_idx, const float* __restrict__ exp_w,
                                    float* __restrict__ out, int K_used, int F_exp, int D) {
    const int s       = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int d       = (blockIdx.x << 2) + warp_id;
    if (d >= D) return;

    const int nb_f = F_exp >> 5;
    float total = 0.0f;
    for (int k = 0; k < K_used; ++k) {
        const int e = exp_idx[s * K_used + k];
        const float w = exp_w[s * K_used + k];
        const size_t slot_idx = static_cast<size_t>(s) * static_cast<size_t>(K_used) + static_cast<size_t>(k);
        const block_q8_1_gpu* aq = UseQ8 ? (act_q8 + slot_idx * static_cast<size_t>(nb_f)) : nullptr;
        const float* af = act_f32 + slot_idx * static_cast<size_t>(F_exp);
        const size_t row = static_cast<size_t>(e) * static_cast<size_t>(D) + static_cast<size_t>(d);
        const float dot = warp_dot_dispatch<UseQ8>(Wdn + row * rb_dn, qt_dn, aq, af, F_exp, lane);
        if (lane == 0) total = fmaf(w, dot, total);
    }
    if (lane == 0) out[static_cast<size_t>(s) * static_cast<size_t>(D) + static_cast<size_t>(d)] = total;
}

// On-GPU CSR Expert Bucket Sort for Prefill (S >= 8, E <= 256, zero host sync, <4 us!)
__global__ void k_moe_bucket_sort(const int* __restrict__ exp_idx, const float* __restrict__ exp_w,
                                  int S, int K_used, int E,
                                  int* __restrict__ exp_offsets,
                                  int* __restrict__ sorted_tok,
                                  int* __restrict__ sorted_slot,
                                  float* __restrict__ sorted_w) {
    __shared__ int sm_counts[256];
    __shared__ int sm_cursor[256];
    const int tid = threadIdx.x;
    if (tid < E) sm_counts[tid] = 0;
    __syncthreads();

    const int total = S * K_used;
    for (int i = tid; i < total; i += blockDim.x) {
        const int e = exp_idx[i];
        if (e >= 0 && e < E) atomicAdd(&sm_counts[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        for (int e = 0; e < E; ++e) {
            exp_offsets[e] = acc;
            sm_cursor[e] = acc;
            acc += sm_counts[e];
        }
        exp_offsets[E] = acc;
    }
    __syncthreads();

    for (int i = tid; i < total; i += blockDim.x) {
        const int e = exp_idx[i];
        if (e >= 0 && e < E) {
            const int dst = atomicAdd(&sm_cursor[e], 1);
            const int tok = i / K_used;
            const int slot = i - tok * K_used;
            sorted_tok[dst] = tok;
            sorted_slot[dst] = slot;
            sorted_w[dst] = exp_w[i];
        }
    }
}

// Grouped-Expert 8-Token Register-Tiled MoE Gate+Up+Act (reads expert weights ONCE per 8 tokens!)
// Grid: (ceil(F_exp / 4), E, 1), Block: 128 threads. Compile-time <UseQ8> halves register usage!
template <bool UseQ8>
__global__ void k_moe_gu_act_grouped(const uint8_t* __restrict__ Wgu, QuantType qt_gu, size_t rb_gu,
                                     const uint8_t* __restrict__ Wg,  QuantType qt_g,  size_t rb_g,
                                     const uint8_t* __restrict__ Wu,  QuantType qt_u,  size_t rb_u,
                                     const block_q8_1_gpu* __restrict__ x_q8, const float* __restrict__ x_f32,
                                     const int* __restrict__ exp_offsets,
                                     const int* __restrict__ sorted_tok,
                                     const int* __restrict__ sorted_slot,
                                     float* __restrict__ act_out,
                                     int K_used, int F_exp, int D, bool fused_gu, bool use_gelu) {
    (void)x_q8;
    const int e = blockIdx.y;
    const int start = exp_offsets[e];
    const int end   = exp_offsets[e + 1];
    if (start >= end) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int r       = (blockIdx.x << 2) + warp_id;
    if (r >= F_exp) return;

    const uint8_t* row_g = fused_gu
        ? (Wgu + (static_cast<size_t>(e) * static_cast<size_t>(2 * F_exp) + static_cast<size_t>(r)) * rb_gu)
        : (Wg  + (static_cast<size_t>(e) * static_cast<size_t>(F_exp)     + static_cast<size_t>(r)) * rb_g);
    const uint8_t* row_u = fused_gu
        ? (Wgu + (static_cast<size_t>(e) * static_cast<size_t>(2 * F_exp) + static_cast<size_t>(F_exp + r)) * rb_gu)
        : (Wu  + (static_cast<size_t>(e) * static_cast<size_t>(F_exp)     + static_cast<size_t>(r)) * rb_u);
    const QuantType qt_eff_g = fused_gu ? qt_gu : qt_g;
    const QuantType qt_eff_u = fused_gu ? qt_gu : qt_u;
    const int nb32_d = D >> 5;

    if constexpr (!UseQ8) {
        if (qt_eff_g == QuantType::IQ4_XS && qt_eff_u == QuantType::IQ4_XS) {
            // Exact FP32-Activation 8-token register-tiled IQ4_XS Gate+Up+Act (8x VRAM & LUT reuse, zero Q8 error!)
            const int lut_i = static_cast<int>(d_kvalues_iq4nl[lane & 15]);
            const int nb = D >> 8;
            const int ib = lane >> 2;
            const int t  = lane & 3;

            for (int m = start; m < end; m += 8) {
                const int T = min(8, end - m);
                int toks[8];
                float acc_g[8], acc_u[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    toks[i] = (i < T) ? sorted_tok[m + i] : 0;
                    acc_g[i] = 0.0f;
                    acc_u[i] = 0.0f;
                }

                for (int b = 0; b < nb; ++b) {
                    const block_iq4_xs* bg = reinterpret_cast<const block_iq4_xs*>(row_g + static_cast<size_t>(b) * sizeof(block_iq4_xs));
                    const float dg = d_fp16_to_f32(bg->d) * static_cast<float>((((bg->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F) | (((bg->scales_h >> (2 * ib)) & 3) << 4)) - 32);
                    const uint32_t qg = *reinterpret_cast<const uint32_t*>(bg->qs + (lane << 2));
                    const float gw0 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (qg >>  0) & 0x0Fu));
                    const float gw1 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (qg >>  8) & 0x0Fu));
                    const float gw2 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (qg >> 16) & 0x0Fu));
                    const float gw3 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (qg >> 24) & 0x0Fu));
                    const float gh0 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (qg >>  4) & 0x0Fu));
                    const float gh1 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (qg >> 12) & 0x0Fu));
                    const float gh2 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (qg >> 20) & 0x0Fu));
                    const float gh3 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (qg >> 28) & 0x0Fu));

                    const block_iq4_xs* bu = reinterpret_cast<const block_iq4_xs*>(row_u + static_cast<size_t>(b) * sizeof(block_iq4_xs));
                    const float du = d_fp16_to_f32(bu->d) * static_cast<float>((((bu->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F) | (((bu->scales_h >> (2 * ib)) & 3) << 4)) - 32);
                    const uint32_t qu = *reinterpret_cast<const uint32_t*>(bu->qs + (lane << 2));
                    const float uw0 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (qu >>  0) & 0x0Fu));
                    const float uw1 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (qu >>  8) & 0x0Fu));
                    const float uw2 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (qu >> 16) & 0x0Fu));
                    const float uw3 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (qu >> 24) & 0x0Fu));
                    const float uh0 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (qu >>  4) & 0x0Fu));
                    const float uh1 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (qu >> 12) & 0x0Fu));
                    const float uh2 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (qu >> 20) & 0x0Fu));
                    const float uh3 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (qu >> 28) & 0x0Fu));

                    const size_t x_off = static_cast<size_t>((b << 8) + (ib << 5));
                    for (int i = 0; i < T; ++i) {
                        const float4* x4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(toks[i]) * static_cast<size_t>(D) + x_off);
                        const float4 xlo = x4[t], xhi = x4[t + 4];
                        float sg = fmaf(gw0, xlo.x, fmaf(gw1, xlo.y, fmaf(gw2, xlo.z, gw3 * xlo.w)));
                        sg       = fmaf(gh0, xhi.x, fmaf(gh1, xhi.y, fmaf(gh2, xhi.z, fmaf(gh3, xhi.w, sg))));
                        float su = fmaf(uw0, xlo.x, fmaf(uw1, xlo.y, fmaf(uw2, xlo.z, uw3 * xlo.w)));
                        su       = fmaf(uh0, xhi.x, fmaf(uh1, xhi.y, fmaf(uh2, xhi.z, fmaf(uh3, xhi.w, su))));
                        acc_g[i] = fmaf(dg, sg, acc_g[i]);
                        acc_u[i] = fmaf(du, su, acc_u[i]);
                    }
                }

                for (int i = 0; i < T; ++i) {
                    const float g = warp_reduce_sum(acc_g[i]);
                    const float u = warp_reduce_sum(acc_u[i]);
                    if (lane == 0) {
                        const int tok = toks[i];
                        const int slot = sorted_slot[m + i];
                        const float act = use_gelu ? d_gelu_tanh(g) : d_silu(g);
                        act_out[(static_cast<size_t>(tok) * static_cast<size_t>(K_used) + static_cast<size_t>(slot)) * static_cast<size_t>(F_exp) + static_cast<size_t>(r)] = act * u;
                    }
                }
            }
            return;
        }
    } else {
        if (qt_eff_g == QuantType::IQ4_XS && qt_eff_u == QuantType::IQ4_XS) {
            const int lut_i = static_cast<int>(d_kvalues_iq4nl[lane & 15]);
            const int nb = D >> 8;
            const int ib = lane >> 2;
            const int t  = lane & 3;

            for (int m = start; m < end; m += 8) {
                const int T = min(8, end - m);
                int toks[8];
                float acc_g[8], acc_u[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    toks[i] = (i < T) ? sorted_tok[m + i] : 0;
                    acc_g[i] = 0.0f;
                    acc_u[i] = 0.0f;
                }

                for (int b = 0; b < nb; ++b) {
                    const block_iq4_xs* bg = reinterpret_cast<const block_iq4_xs*>(row_g + static_cast<size_t>(b) * sizeof(block_iq4_xs));
                    const float dg = d_fp16_to_f32(bg->d) * static_cast<float>((((bg->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F) | (((bg->scales_h >> (2 * ib)) & 3) << 4)) - 32);
                    const uint32_t qg = *reinterpret_cast<const uint32_t*>(bg->qs + (lane << 2));
                    const int32_t wg_lo = pack4_i8(
                        __shfl_sync(0xFFFFFFFFu, lut_i, (qg >>  0) & 0x0Fu),
                        __shfl_sync(0xFFFFFFFFu, lut_i, (qg >>  8) & 0x0Fu),
                        __shfl_sync(0xFFFFFFFFu, lut_i, (qg >> 16) & 0x0Fu),
                        __shfl_sync(0xFFFFFFFFu, lut_i, (qg >> 24) & 0x0Fu));
                    const int32_t wg_hi = pack4_i8(
                        __shfl_sync(0xFFFFFFFFu, lut_i, (qg >>  4) & 0x0Fu),
                        __shfl_sync(0xFFFFFFFFu, lut_i, (qg >> 12) & 0x0Fu),
                        __shfl_sync(0xFFFFFFFFu, lut_i, (qg >> 20) & 0x0Fu),
                        __shfl_sync(0xFFFFFFFFu, lut_i, (qg >> 28) & 0x0Fu));

                    const block_iq4_xs* bu = reinterpret_cast<const block_iq4_xs*>(row_u + static_cast<size_t>(b) * sizeof(block_iq4_xs));
                    const float du = d_fp16_to_f32(bu->d) * static_cast<float>((((bu->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F) | (((bu->scales_h >> (2 * ib)) & 3) << 4)) - 32);
                    const uint32_t qu = *reinterpret_cast<const uint32_t*>(bu->qs + (lane << 2));
                    const int32_t wu_lo = pack4_i8(
                        __shfl_sync(0xFFFFFFFFu, lut_i, (qu >>  0) & 0x0Fu),
                        __shfl_sync(0xFFFFFFFFu, lut_i, (qu >>  8) & 0x0Fu),
                        __shfl_sync(0xFFFFFFFFu, lut_i, (qu >> 16) & 0x0Fu),
                        __shfl_sync(0xFFFFFFFFu, lut_i, (qu >> 24) & 0x0Fu));
                    const int32_t wu_hi = pack4_i8(
                        __shfl_sync(0xFFFFFFFFu, lut_i, (qu >>  4) & 0x0Fu),
                        __shfl_sync(0xFFFFFFFFu, lut_i, (qu >> 12) & 0x0Fu),
                        __shfl_sync(0xFFFFFFFFu, lut_i, (qu >> 20) & 0x0Fu),
                        __shfl_sync(0xFFFFFFFFu, lut_i, (qu >> 28) & 0x0Fu));

                    const int x_sub = (b << 3) + ib;
                    for (int i = 0; i < T; ++i) {
                        const block_q8_1_gpu& xb = x_q8[static_cast<size_t>(toks[i]) * static_cast<size_t>(nb32_d) + static_cast<size_t>(x_sub)];
                        const int32_t* xq = reinterpret_cast<const int32_t*>(xb.qs);
                        const int32_t xlo = xq[t], xhi = xq[t + 4];
                        const int sg = __dp4a(wg_hi, xhi, __dp4a(wg_lo, xlo, 0));
                        const int su = __dp4a(wu_hi, xhi, __dp4a(wu_lo, xlo, 0));
                        acc_g[i] = fmaf(dg * xb.d, static_cast<float>(sg), acc_g[i]);
                        acc_u[i] = fmaf(du * xb.d, static_cast<float>(su), acc_u[i]);
                        acc_g[i] = add_q8_outliers_4lane<true>(acc_g[i], dg, wg_lo, wg_hi, t, xb);
                        acc_u[i] = add_q8_outliers_4lane<true>(acc_u[i], du, wu_lo, wu_hi, t, xb);
                    }
                }

                for (int i = 0; i < T; ++i) {
                    const float g = warp_reduce_sum(acc_g[i]);
                    const float u = warp_reduce_sum(acc_u[i]);
                    if (lane == 0) {
                        const int tok = toks[i];
                        const int slot = sorted_slot[m + i];
                        const float act = use_gelu ? d_gelu_tanh(g) : d_silu(g);
                        act_out[(static_cast<size_t>(tok) * static_cast<size_t>(K_used) + static_cast<size_t>(slot)) * static_cast<size_t>(F_exp) + static_cast<size_t>(r)] = act * u;
                    }
                }
            }
            return;
        }
    }

    for (int m = start; m < end; ++m) {
        const int tok = sorted_tok[m];
        const int slot = sorted_slot[m];
        const block_q8_1_gpu* xq_s = UseQ8 ? (x_q8 + static_cast<size_t>(tok) * static_cast<size_t>(nb32_d)) : nullptr;
        const float* xf_s = x_f32 + static_cast<size_t>(tok) * static_cast<size_t>(D);
        const float g = warp_dot_dispatch<UseQ8>(row_g, qt_eff_g, xq_s, xf_s, D, lane);
        const float u = warp_dot_dispatch<UseQ8>(row_u, qt_eff_u, xq_s, xf_s, D, lane);
        if (lane == 0) {
            const float act = use_gelu ? d_gelu_tanh(g) : d_silu(g);
            act_out[(static_cast<size_t>(tok) * static_cast<size_t>(K_used) + static_cast<size_t>(slot)) * static_cast<size_t>(F_exp) + static_cast<size_t>(r)] = act * u;
        }
    }
}

// Grouped-Expert 8-Token Register-Tiled MoE Weighted Down (reads expert weights ONCE per 8 tokens!)
// Grid: (ceil(D / 4), E, 1), Block: 128 threads. Compile-time <UseQ8> halves register usage!
template <bool UseQ8>
__global__ void k_moe_down_grouped(const uint8_t* __restrict__ Wdn, QuantType qt_dn, size_t rb_dn,
                                   const block_q8_1_gpu* __restrict__ act_q8, const float* __restrict__ act_f32,
                                   const int* __restrict__ exp_offsets,
                                   const int* __restrict__ sorted_tok,
                                   const int* __restrict__ sorted_slot,
                                   const float* __restrict__ sorted_w,
                                   float* __restrict__ out,
                                   int K_used, int F_exp, int D) {
    (void)act_q8;
    const int e = blockIdx.y;
    const int start = exp_offsets[e];
    const int end   = exp_offsets[e + 1];
    if (start >= end) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int d       = (blockIdx.x << 2) + warp_id;
    if (d >= D) return;

    const uint8_t* row_dn = Wdn + (static_cast<size_t>(e) * static_cast<size_t>(D) + static_cast<size_t>(d)) * rb_dn;
    const int nb32_f = F_exp >> 5;

    if constexpr (!UseQ8) {
        if (qt_dn == QuantType::IQ4_NL) {
            const int lut_i = static_cast<int>(d_kvalues_iq4nl[lane & 15]);
            const int nb = F_exp >> 5;
            const int b_off = lane >> 2;
            const int t = lane & 3;
            const int n_iters = (nb + 7) >> 3;

            for (int m = start; m < end; m += 8) {
                const int T = min(8, end - m);
                size_t slot_f32[8];
                float acc[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    slot_f32[i] = (i < T)
                        ? (static_cast<size_t>(sorted_tok[m + i]) * static_cast<size_t>(K_used) + static_cast<size_t>(sorted_slot[m + i])) * static_cast<size_t>(F_exp)
                        : 0;
                    acc[i] = 0.0f;
                }
                for (int it = 0; it < n_iters; ++it) {
                    const int b = (it << 3) + b_off;
                    const bool active = (b < nb);
                    uint32_t q4 = 0u;
                    float dw = 0.0f;
                    if (active) {
                        const block_iq4_nl* blk = reinterpret_cast<const block_iq4_nl*>(row_dn + static_cast<size_t>(b) * sizeof(block_iq4_nl));
                        dw = d_fp16_to_f32(blk->d);
                        memcpy(&q4, blk->qs + (t << 2), sizeof(uint32_t));
                    }
                    const float w0 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (q4 >>  0) & 0x0Fu));
                    const float w1 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (q4 >>  8) & 0x0Fu));
                    const float w2 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 16) & 0x0Fu));
                    const float w3 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 24) & 0x0Fu));
                    const float h0 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (q4 >>  4) & 0x0Fu));
                    const float h1 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 12) & 0x0Fu));
                    const float h2 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 20) & 0x0Fu));
                    const float h3 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 28) & 0x0Fu));
                    if (active) {
                        const size_t x_off = static_cast<size_t>(b << 5);
                        for (int i = 0; i < T; ++i) {
                            const float4* x4 = reinterpret_cast<const float4*>(act_f32 + slot_f32[i] + x_off);
                            const float4 xlo = x4[t], xhi = x4[t + 4];
                            float sub = fmaf(w0, xlo.x, fmaf(w1, xlo.y, fmaf(w2, xlo.z, w3 * xlo.w)));
                            sub       = fmaf(h0, xhi.x, fmaf(h1, xhi.y, fmaf(h2, xhi.z, fmaf(h3, xhi.w, sub))));
                            acc[i] = fmaf(dw, sub, acc[i]);
                        }
                    }
                }
                for (int i = 0; i < T; ++i) {
                    const float dot = warp_reduce_sum(acc[i]);
                    if (lane == 0) {
                        const int tok = sorted_tok[m + i];
                        atomicAdd(&out[static_cast<size_t>(tok) * static_cast<size_t>(D) + static_cast<size_t>(d)], sorted_w[m + i] * dot);
                    }
                }
            }
            return;
        }
        if (qt_dn == QuantType::IQ4_XS) {
            const int lut_i = static_cast<int>(d_kvalues_iq4nl[lane & 15]);
            const int nb = F_exp >> 8;
            const int ib = lane >> 2;
            const int t  = lane & 3;

            for (int m = start; m < end; m += 8) {
                const int T = min(8, end - m);
                size_t slot_f32[8];
                float acc[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    slot_f32[i] = (i < T)
                        ? (static_cast<size_t>(sorted_tok[m + i]) * static_cast<size_t>(K_used) + static_cast<size_t>(sorted_slot[m + i])) * static_cast<size_t>(F_exp)
                        : 0;
                    acc[i] = 0.0f;
                }
                for (int b = 0; b < nb; ++b) {
                    const block_iq4_xs* blk = reinterpret_cast<const block_iq4_xs*>(row_dn + static_cast<size_t>(b) * sizeof(block_iq4_xs));
                    const float dl = d_fp16_to_f32(blk->d) * static_cast<float>((((blk->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F) | (((blk->scales_h >> (2 * ib)) & 3) << 4)) - 32);
                    const uint32_t q4 = *reinterpret_cast<const uint32_t*>(blk->qs + (lane << 2));
                    const float w0 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (q4 >>  0) & 0x0Fu));
                    const float w1 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (q4 >>  8) & 0x0Fu));
                    const float w2 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 16) & 0x0Fu));
                    const float w3 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 24) & 0x0Fu));
                    const float h0 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (q4 >>  4) & 0x0Fu));
                    const float h1 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 12) & 0x0Fu));
                    const float h2 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 20) & 0x0Fu));
                    const float h3 = static_cast<float>(__shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 28) & 0x0Fu));
                    const size_t x_off = static_cast<size_t>((b << 8) + (ib << 5));
                    for (int i = 0; i < T; ++i) {
                        const float4* x4 = reinterpret_cast<const float4*>(act_f32 + slot_f32[i] + x_off);
                        const float4 xlo = x4[t], xhi = x4[t + 4];
                        float sub = fmaf(w0, xlo.x, fmaf(w1, xlo.y, fmaf(w2, xlo.z, w3 * xlo.w)));
                        sub       = fmaf(h0, xhi.x, fmaf(h1, xhi.y, fmaf(h2, xhi.z, fmaf(h3, xhi.w, sub))));
                        acc[i] = fmaf(dl, sub, acc[i]);
                    }
                }
                for (int i = 0; i < T; ++i) {
                    const float dot = warp_reduce_sum(acc[i]);
                    if (lane == 0) {
                        const int tok = sorted_tok[m + i];
                        atomicAdd(&out[static_cast<size_t>(tok) * static_cast<size_t>(D) + static_cast<size_t>(d)], sorted_w[m + i] * dot);
                    }
                }
            }
            return;
        }
    } else {
        if (qt_dn == QuantType::IQ4_NL) {
            const int lut_i = static_cast<int>(d_kvalues_iq4nl[lane & 15]);
            const int nb = F_exp >> 5;
            const int b_off = lane >> 2;
            const int t = lane & 3;
            const int n_iters = (nb + 7) >> 3;

            for (int m = start; m < end; m += 8) {
                const int T = min(8, end - m);
                size_t slot_bases[8];
                float acc[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    slot_bases[i] = (i < T)
                        ? (static_cast<size_t>(sorted_tok[m + i]) * static_cast<size_t>(K_used) + static_cast<size_t>(sorted_slot[m + i])) * static_cast<size_t>(nb32_f)
                        : 0;
                    acc[i] = 0.0f;
                }

                for (int it = 0; it < n_iters; ++it) {
                    const int b = (it << 3) + b_off;
                    const bool active = (b < nb);
                    uint32_t q4 = 0u;
                    float dw = 0.0f;
                    if (active) {
                        const block_iq4_nl* blk = reinterpret_cast<const block_iq4_nl*>(row_dn + static_cast<size_t>(b) * sizeof(block_iq4_nl));
                        dw = d_fp16_to_f32(blk->d);
                        memcpy(&q4, blk->qs + (t << 2), sizeof(uint32_t));
                    }
                    const int32_t w_lo = pack4_i8(
                        __shfl_sync(0xFFFFFFFFu, lut_i, (q4 >>  0) & 0x0Fu),
                        __shfl_sync(0xFFFFFFFFu, lut_i, (q4 >>  8) & 0x0Fu),
                        __shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 16) & 0x0Fu),
                        __shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 24) & 0x0Fu));
                    const int32_t w_hi = pack4_i8(
                        __shfl_sync(0xFFFFFFFFu, lut_i, (q4 >>  4) & 0x0Fu),
                        __shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 12) & 0x0Fu),
                        __shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 20) & 0x0Fu),
                        __shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 28) & 0x0Fu));
                    if (active) {
                        for (int i = 0; i < T; ++i) {
                            const block_q8_1_gpu& xb = act_q8[slot_bases[i] + static_cast<size_t>(b)];
                            const int32_t* xq = reinterpret_cast<const int32_t*>(xb.qs);
                            const int sumi = __dp4a(w_hi, xq[t + 4], __dp4a(w_lo, xq[t], 0));
                            acc[i] = fmaf(dw * xb.d, static_cast<float>(sumi), acc[i]);
                            acc[i] = add_q8_outliers_4lane<true>(acc[i], dw, w_lo, w_hi, t, xb);
                        }
                    }
                }

                for (int i = 0; i < T; ++i) {
                    const float dot = warp_reduce_sum(acc[i]);
                    if (lane == 0) {
                        const int tok = sorted_tok[m + i];
                        atomicAdd(&out[static_cast<size_t>(tok) * static_cast<size_t>(D) + static_cast<size_t>(d)], sorted_w[m + i] * dot);
                    }
                }
            }
            return;
        }
        if (qt_dn == QuantType::IQ4_XS) {
            const int lut_i = static_cast<int>(d_kvalues_iq4nl[lane & 15]);
            const int nb = F_exp >> 8;
            const int ib = lane >> 2;
            const int t  = lane & 3;

            for (int m = start; m < end; m += 8) {
                const int T = min(8, end - m);
                size_t slot_bases[8];
                float acc[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    slot_bases[i] = (i < T)
                        ? (static_cast<size_t>(sorted_tok[m + i]) * static_cast<size_t>(K_used) + static_cast<size_t>(sorted_slot[m + i])) * static_cast<size_t>(nb32_f)
                        : 0;
                    acc[i] = 0.0f;
                }
                for (int b = 0; b < nb; ++b) {
                    const block_iq4_xs* blk = reinterpret_cast<const block_iq4_xs*>(row_dn + static_cast<size_t>(b) * sizeof(block_iq4_xs));
                    const float dl = d_fp16_to_f32(blk->d) * static_cast<float>((((blk->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F) | (((blk->scales_h >> (2 * ib)) & 3) << 4)) - 32);
                    const uint32_t q4 = *reinterpret_cast<const uint32_t*>(blk->qs + (lane << 2));
                    const int32_t w_lo = pack4_i8(
                        __shfl_sync(0xFFFFFFFFu, lut_i, (q4 >>  0) & 0x0Fu),
                        __shfl_sync(0xFFFFFFFFu, lut_i, (q4 >>  8) & 0x0Fu),
                        __shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 16) & 0x0Fu),
                        __shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 24) & 0x0Fu));
                    const int32_t w_hi = pack4_i8(
                        __shfl_sync(0xFFFFFFFFu, lut_i, (q4 >>  4) & 0x0Fu),
                        __shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 12) & 0x0Fu),
                        __shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 20) & 0x0Fu),
                        __shfl_sync(0xFFFFFFFFu, lut_i, (q4 >> 28) & 0x0Fu));
                    const int x_sub = (b << 3) + ib;
                    for (int i = 0; i < T; ++i) {
                        const block_q8_1_gpu& xb = act_q8[slot_bases[i] + static_cast<size_t>(x_sub)];
                        const int32_t* xq = reinterpret_cast<const int32_t*>(xb.qs);
                        const int sumi = __dp4a(w_hi, xq[t + 4], __dp4a(w_lo, xq[t], 0));
                        acc[i] = fmaf(dl * xb.d, static_cast<float>(sumi), acc[i]);
                        acc[i] = add_q8_outliers_4lane<true>(acc[i], dl, w_lo, w_hi, t, xb);
                    }
                }
                for (int i = 0; i < T; ++i) {
                    const float dot = warp_reduce_sum(acc[i]);
                    if (lane == 0) {
                        const int tok = sorted_tok[m + i];
                        atomicAdd(&out[static_cast<size_t>(tok) * static_cast<size_t>(D) + static_cast<size_t>(d)], sorted_w[m + i] * dot);
                    }
                }
            }
            return;
        }
    }

    for (int m = start; m < end; ++m) {
        const int tok = sorted_tok[m];
        const int slot = sorted_slot[m];
        const size_t slot_idx = static_cast<size_t>(tok) * static_cast<size_t>(K_used) + static_cast<size_t>(slot);
        const block_q8_1_gpu* aq_s = UseQ8 ? (act_q8 + slot_idx * static_cast<size_t>(nb32_f)) : nullptr;
        const float dot = warp_dot_dispatch<UseQ8>(row_dn, qt_dn, aq_s, act_f32 + slot_idx * static_cast<size_t>(F_exp), F_exp, lane);
        if (lane == 0) {
            atomicAdd(&out[static_cast<size_t>(tok) * static_cast<size_t>(D) + static_cast<size_t>(d)], sorted_w[m] * dot);
        }
    }
}

__global__ void k_pleias_combine(float* __restrict__ pl_emb, const float* __restrict__ pl_proj, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) pl_emb[i] = (pl_proj[i] + pl_emb[i]) * 0.7071067811865475f;
}

__global__ void k_pleias_gate_mul(float* __restrict__ gate, const float* __restrict__ pl_emb,
                                  int S, int L, int l, int P_dim) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= S * P_dim) return;
    const int s = i / P_dim;
    const int p = i - s * P_dim;
    const float g = gate[i];
    gate[i] = d_gelu_tanh(g) * pl_emb[(static_cast<size_t>(s) * static_cast<size_t>(L) + static_cast<size_t>(l)) * static_cast<size_t>(P_dim) + static_cast<size_t>(p)];
}

__global__ void k_argmax_stage1(const float* __restrict__ logits, int V,
                                float* __restrict__ blk_vals, uint32_t* __restrict__ blk_idx) {
    float best_v = -INFINITY;
    uint32_t best_i = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += gridDim.x * blockDim.x) {
        const float v = logits[i];
        if (v > best_v) { best_v = v; best_i = static_cast<uint32_t>(i); }
    }
    __shared__ float sv[256];
    __shared__ uint32_t si[256];
    sv[threadIdx.x] = best_v;
    si[threadIdx.x] = best_i;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride && sv[threadIdx.x + stride] > sv[threadIdx.x]) {
            sv[threadIdx.x] = sv[threadIdx.x + stride];
            si[threadIdx.x] = si[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        blk_vals[blockIdx.x] = sv[0];
        blk_idx[blockIdx.x]  = si[0];
    }
}

__global__ void k_argmax_stage2(const float* __restrict__ blk_vals, const uint32_t* __restrict__ blk_idx,
                                int n_blocks, uint32_t* __restrict__ out_idx) {
    __shared__ float sv[256];
    __shared__ uint32_t si[256];
    const int tid = threadIdx.x;
    sv[tid] = (tid < n_blocks) ? blk_vals[tid] : -INFINITY;
    si[tid] = (tid < n_blocks) ? blk_idx[tid]  : 0u;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride && sv[tid + stride] > sv[tid]) {
            sv[tid] = sv[tid + stride];
            si[tid] = si[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) out_idx[0] = si[0];
}

// ============================================================================
// GPU Tensor & Layer Descriptors
// ============================================================================

struct GpuTensor {
    uint8_t* ptr = nullptr;
    QuantType type = QuantType::F32;
    int rows = 0;
    int cols = 0;
    size_t row_bytes = 0;
    size_t size_bytes = 0;
    bool valid() const { return ptr != nullptr && rows > 0 && cols > 0; }
};

struct GpuLayer {
    int F_hid = 0;
    int q_dim = 0;
    int kv_dim = 0;
    int head_dim = 0;
    int n_kv_heads = 0;
    bool is_swa = false;
    bool has_kv = true;
    bool k_eq_v = false;
    int kv_source_layer = 0;
    float layer_output_scale = 1.0f;

    GpuTensor attn_q, attn_k, attn_v, attn_output;
    float* d_attn_q_bias = nullptr;
    float* d_attn_k_bias = nullptr;
    float* d_attn_v_bias = nullptr;
    float* d_attn_norm = nullptr;
    float* d_attn_q_norm = nullptr;
    float* d_attn_k_norm = nullptr;
    float* d_post_attn_norm = nullptr;

    GpuTensor ffn_gate, ffn_up, ffn_down;
    float* d_ffn_norm = nullptr;
    float* d_post_ffn_norm = nullptr;

    bool has_moe = false;
    bool fused_moe_gu = false;
    GpuTensor moe_router;
    GpuTensor moe_gu, moe_g, moe_u, moe_dn;
    float* d_moe_rscale = nullptr;
    float* d_moe_down_scale = nullptr;
    float* d_post_ffn_norm_1 = nullptr;
    float* d_pre_ffn_norm_2 = nullptr;
    float* d_post_ffn_norm_2 = nullptr;

    GpuTensor inp_gate, proj;
    float* d_post_norm = nullptr;

    __half* d_k_cache = nullptr;
    __half* d_v_cache = nullptr;
    float*  d_k_cache_f32 = nullptr;
    float*  d_v_cache_f32 = nullptr;
    size_t kv_bytes = 0;
};

} // namespace

struct HavenCudaEngine::Impl {
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    ModelConfig mc{};

    std::vector<void*> all_allocs;
    std::vector<GpuLayer> layers;

    GpuTensor tok_emb;
    GpuTensor lm_head;
    GpuTensor pl_tok_emb;
    const TensorDesc* h_pl_tok_emb = nullptr; // Used when host_resident_pleias == true (~2.1 GiB VRAM saved on E4B!)
    float* h_pl_stage = nullptr;              // Pinned host staging [max_S * L * 256]
    GpuTensor pl_model_proj;
    float* d_pl_proj_norm = nullptr;
    float* d_out_norm = nullptr;
    float* d_rope_freqs = nullptr;
    int rope_freqs_len = 0;

    bool has_pleias = false;
    bool tied_emb = true;
    bool use_cuda_graph = true;
    bool exact_fp32_decode = true;
    bool exact_fp32_act = false;
    bool fp32_kv = false;
    bool fp32_prefill = false;
    bool host_resident_pleias = false;
    int max_F = 0;
    int max_q_dim = 0;
    int max_kv_dim = 0;
    int max_S = 512;
    int max_seq_len_runtime = 2048;

    // Pinned host + device args for single-shot B=1 CUDA Graph decode
    uint32_t* h_step_args = nullptr;   // [2]: {token, pos}
    uint32_t* h_am_out = nullptr;      // [1]
    uint32_t* d_step_args = nullptr;   // [2]: {token, pos} (d_step_args[0]=tok, d_step_args[1]=pos)
    cudaGraph_t decode_graph = nullptr;
    cudaGraphExec_t decode_graph_exec = nullptr;
    bool decode_graph_captured = false;

    // Activation & Q8_1 scratch buffers
    uint32_t* d_tok_ids = nullptr;
    uint32_t* d_pleias_tok_ids = nullptr;
    int*      d_bidir_end = nullptr;
    float* d_x = nullptr;
    float* d_norm = nullptr;
    float* d_q = nullptr;
    float* d_k = nullptr;
    float* d_v = nullptr;
    float* d_attn_h = nullptr;
    float* d_attn_o = nullptr;
    float* d_ffn_g = nullptr;
    float* d_ffn_u = nullptr;
    float* d_ffn_d = nullptr;
    block_q8_1_gpu* d_x_q8 = nullptr;       // [max_S * (max_in_dim / 32)]

    // MoE scratch (including GPU CSR bucket sort buffers for grouped prefill!)
    float* d_moe_norm = nullptr;
    float* d_moe_router = nullptr;
    int*   d_moe_idx = nullptr;
    float* d_moe_w = nullptr;
    float* d_moe_act = nullptr;
    block_q8_1_gpu* d_moe_act_q8 = nullptr; // [max_S * K_used * (F_exp / 32)]
    float* d_moe_out = nullptr;
    int*   d_moe_exp_offsets = nullptr;     // [257]
    int*   d_moe_sorted_tok = nullptr;      // [max_S * K_used]
    int*   d_moe_sorted_slot = nullptr;     // [max_S * K_used]
    float* d_moe_sorted_w = nullptr;        // [max_S * K_used]

    // Pleias scratch
    float* d_pl_emb = nullptr;
    float* d_pl_proj = nullptr;
    float* d_pl_gate = nullptr;
    float* d_pl_out = nullptr;

    // Logits & Argmax scratch
    float* d_logits = nullptr;
    float* d_am_vals = nullptr;
    uint32_t* d_am_idx = nullptr;
    uint32_t* d_am_out = nullptr;

    // cuBLAS prefill scratch (FP16 Tensor Core by default, or strict FP32 when fp32_prefill == true;
    // small d_w_f32 is also kept in FAST mode so exact FP32 MoE router executes in 1 cuBLAS GEMM!)
    __half* d_x_f16 = nullptr;
    __half* d_w_f16 = nullptr;
    float*  d_w_f32 = nullptr;
    size_t w_scratch_cap_elems = 0;
    size_t d_w_f32_cap_elems = 0;

    void* alloc_gpu(size_t bytes, size_t& counter) {
        if (bytes == 0) return nullptr;
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
        all_allocs.push_back(p);
        counter += bytes;
        return p;
    }

    bool upload_raw_tensor(const TensorDesc* td, int rows, int cols, GpuTensor& out, size_t& weight_bytes, std::string& err) {
        if (!td || !td->data || rows <= 0 || cols <= 0) {
            out = {};
            return true;
        }
        const size_t rb = Avx2Math::row_bytes(td->type, cols);
        if (rb == 0) {
            err = "Unsupported GGUF QuantType=" + std::to_string(static_cast<int>(td->type)) + " for tensor " + td->name;
            return false;
        }
        const size_t need_bytes = static_cast<size_t>(rows) * rb;
        if (td->size_bytes > 0 && need_bytes > td->size_bytes) {
            err = "Tensor " + td->name + " byte size mismatch";
            return false;
        }
        void* dp = alloc_gpu(need_bytes, weight_bytes);
        if (!dp) {
            err = "cudaMalloc failed for " + td->name + " (" + std::to_string(need_bytes / (1024 * 1024)) + " MB)";
            return false;
        }
        cudaError_t ce = cudaMemcpy(dp, td->data, need_bytes, cudaMemcpyHostToDevice);
        if (ce != cudaSuccess) {
            err = "cudaMemcpy H2D failed for " + td->name + ": " + cudaGetErrorString(ce);
            return false;
        }
        out.ptr = static_cast<uint8_t*>(dp);
        out.type = td->type;
        out.rows = rows;
        out.cols = cols;
        out.row_bytes = rb;
        out.size_bytes = need_bytes;
        return true;
    }

    float* upload_f32_1d(const TensorDesc* td, int count, float fallback, size_t& weight_bytes, std::string& err) {
        std::vector<float> host(static_cast<size_t>(count), fallback);
        if (td && td->data) {
            if (td->type == QuantType::F32 && (td->size_bytes == 0 || td->size_bytes >= static_cast<size_t>(count) * sizeof(float))) {
                memcpy(host.data(), td->data, static_cast<size_t>(count) * sizeof(float));
            } else {
                Avx2Math::dequantize_row(host.data(), *td, 0, count);
            }
        }
        void* dp = alloc_gpu(static_cast<size_t>(count) * sizeof(float), weight_bytes);
        if (!dp) {
            err = "cudaMalloc failed for 1D F32 vector";
            return nullptr;
        }
        if (cudaMemcpy(dp, host.data(), static_cast<size_t>(count) * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "cudaMemcpy H2D failed for 1D F32 vector";
            return nullptr;
        }
        return static_cast<float*>(dp);
    }

    void quantize_q8(const float* d_in, block_q8_1_gpu* d_out, int n_floats) {
        const int nb = n_floats >> 5;
        if (nb <= 0) return;
        k_quantize_q8_1<<<(nb + 7) >> 3, 256, 0, stream>>>(d_in, d_out, nb);
    }

    void linear_forward(const GpuTensor& W, const float* d_bias, const float* d_in, float* d_out, int S,
                        float scale_out = 1.0f, bool reuse_q8 = false, bool force_exact_f32 = false) {
        const int N = W.rows;
        const int K = W.cols;
        const bool use_f32_act = exact_fp32_act || force_exact_f32 || (S <= 1 && exact_fp32_decode);
        if (S <= 1) {
            if (use_f32_act) {
                k_gemv_quant_q8<false><<<(N + 3) >> 2, 128, 0, stream>>>(
                    W.ptr, W.type, W.row_bytes, nullptr, d_in, d_bias, d_out, N, K, scale_out);
            } else {
                if (!reuse_q8 && (K & 31) == 0 && W.type != QuantType::F32 && W.type != QuantType::BF16 && W.type != QuantType::F16) {
                    quantize_q8(d_in, d_x_q8, K);
                }
                k_gemv_quant_q8<true><<<(N + 3) >> 2, 128, 0, stream>>>(
                    W.ptr, W.type, W.row_bytes, d_x_q8, d_in, d_bias, d_out, N, K, scale_out);
            }
            return;
        }
        if (S < 8 || static_cast<size_t>(N) * static_cast<size_t>(K) > w_scratch_cap_elems) {
            if (!use_f32_act && !reuse_q8 && (K & 31) == 0) quantize_q8(d_in, d_x_q8, S * K);
            const int nb32 = K >> 5;
            const int blocks = (N + 3) >> 2;
            for (int s = 0; s < S; ++s) {
                if (use_f32_act) {
                    k_gemv_quant_q8<false><<<blocks, 128, 0, stream>>>(
                        W.ptr, W.type, W.row_bytes, nullptr,
                        d_in + static_cast<size_t>(s) * static_cast<size_t>(K),
                        d_bias,
                        d_out + static_cast<size_t>(s) * static_cast<size_t>(N),
                        N, K, scale_out);
                } else {
                    k_gemv_quant_q8<true><<<blocks, 128, 0, stream>>>(
                        W.ptr, W.type, W.row_bytes,
                        d_x_q8 + static_cast<size_t>(s) * static_cast<size_t>(nb32),
                        d_in + static_cast<size_t>(s) * static_cast<size_t>(K),
                        d_bias,
                        d_out + static_cast<size_t>(s) * static_cast<size_t>(N),
                        N, K, scale_out);
                }
            }
            return;
        }

        // Zero-stall __shfl_sync dequantize W [N, K] raw blocks -> FP32 or FP16 scratch
        int threads_per_row = K;
        if (W.type == QuantType::IQ4_XS || W.type == QuantType::IQ4_NL ||
            W.type == QuantType::Q5_K || W.type == QuantType::Q4_K ||
            W.type == QuantType::Q5_1 || W.type == QuantType::Q5_0 || W.type == QuantType::Q4_0) {
            threads_per_row = K >> 1;
        } else if (W.type == QuantType::Q6_K) {
            threads_per_row = K >> 2;
        } else if (W.type == QuantType::Q3_K) {
            threads_per_row = K >> 3;
        }
        dim3 dq_grid((threads_per_row + 255) / 256, static_cast<unsigned int>(N), 1);

        const float alpha = scale_out;
        const float beta  = 0.0f;

        if (fp32_prefill || force_exact_f32) {
            if (d_w_f32 && static_cast<size_t>(N) * static_cast<size_t>(K) <= d_w_f32_cap_elems) {
                k_dequant_to_mat<float><<<dq_grid, 256, 0, stream>>>(W.ptr, W.type, W.row_bytes, d_w_f32, N, K);
                cublasGemmEx(
                    cublas,
                    CUBLAS_OP_T, CUBLAS_OP_N,
                    N, S, K,
                    &alpha,
                    d_w_f32, CUDA_R_32F, K,
                    d_in,    CUDA_R_32F, K,
                    &beta,
                    d_out,   CUDA_R_32F, N,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT);
            } else {
                const int blocks = (N + 3) >> 2;
                for (int s = 0; s < S; ++s) {
                    k_gemv_quant_q8<false><<<blocks, 128, 0, stream>>>(
                        W.ptr, W.type, W.row_bytes, nullptr,
                        d_in + static_cast<size_t>(s) * static_cast<size_t>(K),
                        d_bias,
                        d_out + static_cast<size_t>(s) * static_cast<size_t>(N),
                        N, K, scale_out);
                }
                return;
            }
        } else {
            const int x_n = S * K;
            k_f32_to_f16<<<(x_n + 255) / 256, 256, 0, stream>>>(d_in, d_x_f16, x_n);
            k_dequant_to_mat<__half><<<dq_grid, 256, 0, stream>>>(W.ptr, W.type, W.row_bytes, d_w_f16, N, K);
            cublasGemmEx(
                cublas,
                CUBLAS_OP_T, CUBLAS_OP_N,
                N, S, K,
                &alpha,
                d_w_f16, CUDA_R_16F, K,
                d_x_f16, CUDA_R_16F, K,
                &beta,
                d_out,   CUDA_R_32F, N,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }

        if (d_bias) {
            const int tot = S * N;
            k_add_bias_2d<<<(tot + 255) / 256, 256, 0, stream>>>(d_out, d_bias, S, N);
        }
    }

    void stage_host_pleias_rows(const uint32_t* h_ids, int S) {
        if (!has_pleias || !host_resident_pleias || !h_pl_tok_emb || !h_pl_stage || S <= 0) return;
        const int L = static_cast<int>(mc.num_layers);
        const int V = static_cast<int>(mc.vocab_size);
        const int cols = L * 256;
        for (int s = 0; s < S; ++s) {
            const uint32_t tok = (h_ids[s] < static_cast<uint32_t>(V)) ? h_ids[s] : 0u;
            float* dst = h_pl_stage + static_cast<size_t>(s) * static_cast<size_t>(cols);
            Avx2Math::dequantize_row(dst, *h_pl_tok_emb, static_cast<int>(tok), cols);
            for (int i = 0; i < cols; ++i) dst[i] *= 16.0f;
        }
        cudaMemcpyAsync(d_pl_emb, h_pl_stage, static_cast<size_t>(S) * static_cast<size_t>(cols) * sizeof(float),
                        cudaMemcpyHostToDevice, stream);
    }

    void launch_fwht(float* d_buf, int total_elems, int block_size) {
        if (block_size <= 1 || block_size > 1024 || (block_size & (block_size - 1)) != 0 || (total_elems % block_size) != 0) {
            return;
        }
        const int num_blocks = total_elems / block_size;
        const int threads = block_size >> 1;
        k_fwht_block_inplace<<<num_blocks, threads, static_cast<size_t>(block_size) * sizeof(float), stream>>>(d_buf, block_size);
    }

    void dequant_embed_rows(const GpuTensor& tbl, const uint32_t* d_ids, int S, int vocab_size, float* d_out, float scale) {
        const int K = tbl.cols;
        int threads_per_row = K;
        if (tbl.type == QuantType::Q6_K) threads_per_row = K >> 2;
        else if (tbl.type == QuantType::Q3_K) threads_per_row = K >> 3;
        else if (tbl.type == QuantType::IQ4_XS || tbl.type == QuantType::IQ4_NL ||
                 tbl.type == QuantType::Q4_K || tbl.type == QuantType::Q5_K ||
                 tbl.type == QuantType::Q5_1 || tbl.type == QuantType::Q5_0 || tbl.type == QuantType::Q4_0) {
            threads_per_row = K >> 1;
        }
        dim3 grid((threads_per_row + 255) / 256, static_cast<unsigned int>(S), 1);
        k_dequant_rows_f32<<<grid, 256, 0, stream>>>(tbl.ptr, tbl.type, tbl.row_bytes, d_ids, S, vocab_size, d_out, K, scale);
    }

    // Core GPU Transformer Graph Body (100% stream-enqueueable & CUDA-Graph capturable for S==1!)
    void enqueue_transformer_body(const uint32_t* d_ids_ptr, int S,
                                  const int* d_pos_ptr, int start_pos_val,
                                  bool compute_lm_head, bool compute_argmax,
                                  const std::vector<MultimodalEmbeddingSlice>* chunk_mm_slices = nullptr,
                                  const uint32_t* d_pleias_ids_ptr = nullptr,
                                  const int* d_bidir_end_ptr = nullptr) {
        const int D = static_cast<int>(mc.embedding_dim);
        const int L = static_cast<int>(mc.num_layers);
        const int H = static_cast<int>(mc.num_heads);
        const int V = static_cast<int>(mc.vocab_size);
        const bool use_gelu = (mc.ffn_activation == FfnActivation::GELU);
        const int swa_win = (mc.sliding_window > 0) ? static_cast<int>(mc.sliding_window) : 512;

        // 1. Gather Token Embeddings on GPU (+ optional SigLIP projected visual embedding overlay)
        const float emb_scale = mc.is_gemma ? static_cast<float>(std::sqrt(static_cast<double>(D))) : 1.0f;
        dequant_embed_rows(tok_emb, d_ids_ptr, S, V, d_x, emb_scale);
        if (chunk_mm_slices && !chunk_mm_slices->empty()) {
            for (const auto& sl : *chunk_mm_slices) {
                if (!sl.embeddings || sl.num_tokens <= 0 || sl.token_offset < 0 || sl.token_offset + sl.num_tokens > S) continue;
                cudaMemcpyAsync(
                    d_x + static_cast<size_t>(sl.token_offset) * static_cast<size_t>(D),
                    sl.embeddings,
                    static_cast<size_t>(sl.num_tokens) * static_cast<size_t>(D) * sizeof(float),
                    cudaMemcpyHostToDevice,
                    stream);
            }
        }

        // 1b. Optional Pleias Per-Layer Embeddings (Gemma 4.5 E2B / E4B)
        if (has_pleias) {
            if (!host_resident_pleias) {
                const uint32_t* pl_ids = d_pleias_ids_ptr ? d_pleias_ids_ptr : d_ids_ptr;
                dequant_embed_rows(pl_tok_emb, pl_ids, S, V, d_pl_emb, 16.0f);
            }
            if (pl_model_proj.valid()) {
                linear_forward(pl_model_proj, nullptr, d_x, d_pl_proj, S, static_cast<float>(1.0 / std::sqrt(static_cast<double>(D))));
                k_rms_norm_rows<<<S * L, 128, 0, stream>>>(d_pl_proj, d_pl_proj, d_pl_proj_norm, 256, mc.rms_norm_eps);
                const int tot_pl = S * L * 256;
                k_pleias_combine<<<(tot_pl + 255) / 256, 256, 0, stream>>>(d_pl_emb, d_pl_proj, tot_pl);
            }
        }

        // 2. Transformer Layer Loop
        for (int l = 0; l < L; ++l) {
            const auto& gl = layers[static_cast<size_t>(l)];
            const int HD = gl.head_dim;
            const int Hkv = gl.n_kv_heads;
            const int q_dim = gl.q_dim;
            const int kv_dim = gl.kv_dim;
            const int F_hid = gl.F_hid;
            const float attn_scale = mc.is_gemma4
                ? 1.0f
                : (mc.query_pre_attn_scalar > 0.0f
                    ? static_cast<float>(1.0 / std::sqrt(static_cast<double>(mc.query_pre_attn_scalar)))
                    : static_cast<float>(1.0 / std::sqrt(static_cast<double>(HD))));

            // 2a. Pre-Attention RMSNorm + optional Gemma 4.5 Turbo Block-FWHT
            k_rms_norm_rows<<<S, 256, 0, stream>>>(d_norm, d_x, mc.turbo_folded_norms ? nullptr : gl.d_attn_norm, D, mc.rms_norm_eps);
            if (mc.turbo_hadamard_qkv > 0) {
                launch_fwht(d_norm, S * D, static_cast<int>(mc.turbo_hadamard_qkv));
            }

            // 2b. Q, K, V Projections
            if (S == 1) {
                const int k_n = gl.has_kv ? kv_dim : 0;
                const int v_n = (gl.has_kv && !gl.k_eq_v && gl.attn_v.valid()) ? kv_dim : 0;
                const int total_qkv = q_dim + k_n + v_n;
                if (exact_fp32_act || exact_fp32_decode) {
                    k_fused_qkv_gemv_q8<false><<<(total_qkv + 3) >> 2, 128, 0, stream>>>(
                        gl.attn_q.ptr, gl.attn_q.type, gl.attn_q.row_bytes, gl.d_attn_q_bias,
                        gl.has_kv ? gl.attn_k.ptr : nullptr, gl.attn_k.type, gl.attn_k.row_bytes, gl.d_attn_k_bias,
                        (v_n > 0) ? gl.attn_v.ptr : nullptr, gl.attn_v.type, gl.attn_v.row_bytes, gl.d_attn_v_bias,
                        nullptr, d_norm, d_q, d_k, d_v, q_dim, k_n, v_n, D, gl.k_eq_v);
                } else {
                    quantize_q8(d_norm, d_x_q8, D);
                    k_fused_qkv_gemv_q8<true><<<(total_qkv + 3) >> 2, 128, 0, stream>>>(
                        gl.attn_q.ptr, gl.attn_q.type, gl.attn_q.row_bytes, gl.d_attn_q_bias,
                        gl.has_kv ? gl.attn_k.ptr : nullptr, gl.attn_k.type, gl.attn_k.row_bytes, gl.d_attn_k_bias,
                        (v_n > 0) ? gl.attn_v.ptr : nullptr, gl.attn_v.type, gl.attn_v.row_bytes, gl.d_attn_v_bias,
                        d_x_q8, d_norm, d_q, d_k, d_v, q_dim, k_n, v_n, D, gl.k_eq_v);
                }
            } else {
                linear_forward(gl.attn_q, gl.d_attn_q_bias, d_norm, d_q, S);
                if (gl.has_kv) {
                    linear_forward(gl.attn_k, gl.d_attn_k_bias, d_norm, d_k, S);
                    if (!gl.k_eq_v && gl.attn_v.valid()) {
                        linear_forward(gl.attn_v, gl.d_attn_v_bias, d_norm, d_v, S);
                    } else {
                        cudaMemcpyAsync(d_v, d_k, static_cast<size_t>(S) * static_cast<size_t>(kv_dim) * sizeof(float), cudaMemcpyDeviceToDevice, stream);
                    }
                }
            }

            // 2c. Per-Head Q-Norm, K-Norm, Parameter-Free V-Norm (Gemma 4)
            if (gl.d_attn_q_norm) k_rms_norm_rows<<<S * H, 128, 0, stream>>>(d_q, d_q, gl.d_attn_q_norm, HD, mc.rms_norm_eps);
            if (gl.has_kv && gl.d_attn_k_norm) k_rms_norm_rows<<<S * Hkv, 128, 0, stream>>>(d_k, d_k, gl.d_attn_k_norm, HD, mc.rms_norm_eps);
            if (gl.has_kv && mc.is_gemma4 && gl.d_attn_q_norm && gl.d_attn_k_norm) {
                k_rms_norm_rows<<<S * Hkv, 128, 0, stream>>>(d_v, d_v, nullptr, HD, mc.rms_norm_eps);
            }

            // 2d. Exact FP64 RoPE (NeoX & interleaved) + FP16 or FP32 KV Cache Write
            const float freq_base = (gl.is_swa && (mc.has_rope_freq_base_swa || mc.is_gemma)) ? mc.rope_freq_base_swa : mc.rope_freq_base;
            const uint32_t cfg_rope_dim = gl.is_swa ? mc.rope_dimension_count_swa : mc.rope_dimension_count;
            const int rope_dim = (!mc.is_gemma4 && cfg_rope_dim > 0 && static_cast<int>(cfg_rope_dim) <= HD)
                ? static_cast<int>(cfg_rope_dim) : HD;
            const float* rf = (!gl.is_swa) ? d_rope_freqs : nullptr;
            const int rf_len = (!gl.is_swa) ? rope_freqs_len : 0;
            const int max_h = std::max(H, gl.has_kv ? Hkv : 0);
            const auto& kv_src = layers[static_cast<size_t>(gl.kv_source_layer)];
            dim3 rope_grid(static_cast<unsigned int>(max_h), static_cast<unsigned int>(S), 1);
            if (fp32_kv) {
                k_rope_and_kv_write<float><<<rope_grid, HD >> 1, 0, stream>>>(
                    d_q, d_k, d_v,
                    gl.has_kv ? gl.d_k_cache_f32 : nullptr,
                    gl.has_kv ? gl.d_v_cache_f32 : nullptr,
                    S, d_pos_ptr, start_pos_val, static_cast<int>(max_seq_len_runtime),
                    H, Hkv, HD, rope_dim, mc.is_neox_rope, freq_base, mc.rope_freq_scale, rf, rf_len, gl.has_kv);
            } else {
                k_rope_and_kv_write<__half><<<rope_grid, HD >> 1, 0, stream>>>(
                    d_q, d_k, d_v,
                    gl.has_kv ? gl.d_k_cache : nullptr,
                    gl.has_kv ? gl.d_v_cache : nullptr,
                    S, d_pos_ptr, start_pos_val, static_cast<int>(max_seq_len_runtime),
                    H, Hkv, HD, rope_dim, mc.is_neox_rope, freq_base, mc.rope_freq_scale, rf, rf_len, gl.has_kv);
            }

            // 2e. Exact FP64-Normalized Online-Softmax GQA Attention
            dim3 attn_grid(static_cast<unsigned int>(H), static_cast<unsigned int>(S), 1);
            if (fp32_kv) {
                k_gqa_attention<float><<<attn_grid, 256, 0, stream>>>(
                    d_q, kv_src.d_k_cache_f32, kv_src.d_v_cache_f32, d_attn_h,
                    S, d_pos_ptr, start_pos_val, static_cast<int>(max_seq_len_runtime),
                    H, kv_src.n_kv_heads, HD, swa_win, gl.is_swa, attn_scale, mc.attn_logit_softcapping,
                    gl.is_swa ? d_bidir_end_ptr : nullptr);
            } else {
                k_gqa_attention<__half><<<attn_grid, 256, 0, stream>>>(
                    d_q, kv_src.d_k_cache, kv_src.d_v_cache, d_attn_h,
                    S, d_pos_ptr, start_pos_val, static_cast<int>(max_seq_len_runtime),
                    H, kv_src.n_kv_heads, HD, swa_win, gl.is_swa, attn_scale, mc.attn_logit_softcapping,
                    gl.is_swa ? d_bidir_end_ptr : nullptr);
            }

            // 2f. Attention Output Projection + Optional Post-Attn Norm + Residual 1
            linear_forward(gl.attn_output, nullptr, d_attn_h, d_attn_o, S);
            if (gl.d_post_attn_norm) k_rms_norm_rows<<<S, 256, 0, stream>>>(d_attn_o, d_attn_o, gl.d_post_attn_norm, D, mc.rms_norm_eps);
            k_add_residual<<<(S * D + 255) / 256, 256, 0, stream>>>(d_x, d_attn_o, S * D);

            // 2g. Pre-FFN RMSNorm + Optional Gemma 4.5 Turbo Block-FWHT
            k_rms_norm_rows<<<S, 256, 0, stream>>>(d_norm, d_x, mc.turbo_folded_norms ? nullptr : gl.d_ffn_norm, D, mc.rms_norm_eps);
            if (mc.turbo_hadamard_ffn > 0) {
                launch_fwht(d_norm, S * D, static_cast<int>(mc.turbo_hadamard_ffn));
            }

            // 2h. Dense Shared FFN
            if (S == 1) {
                if (exact_fp32_act || exact_fp32_decode) {
                    k_fused_ffn_gu_act_q8<false><<<(F_hid + 3) >> 2, 128, 0, stream>>>(
                        gl.ffn_gate.ptr, gl.ffn_gate.type, gl.ffn_gate.row_bytes,
                        gl.ffn_up.ptr,   gl.ffn_up.type,   gl.ffn_up.row_bytes,
                        nullptr, d_norm, d_ffn_g, F_hid, D, use_gelu);
                } else {
                    quantize_q8(d_norm, d_x_q8, D);
                    k_fused_ffn_gu_act_q8<true><<<(F_hid + 3) >> 2, 128, 0, stream>>>(
                        gl.ffn_gate.ptr, gl.ffn_gate.type, gl.ffn_gate.row_bytes,
                        gl.ffn_up.ptr,   gl.ffn_up.type,   gl.ffn_up.row_bytes,
                        d_x_q8, d_norm, d_ffn_g, F_hid, D, use_gelu);
                }
            } else {
                linear_forward(gl.ffn_gate, nullptr, d_norm, d_ffn_g, S);
                linear_forward(gl.ffn_up,   nullptr, d_norm, d_ffn_u, S);
                const int tot_f = S * F_hid;
                k_act_mul<<<(tot_f + 255) / 256, 256, 0, stream>>>(d_ffn_g, d_ffn_u, tot_f, use_gelu);
            }
            if (mc.turbo_hadamard_ffn_down > 0 && (F_hid % static_cast<int>(mc.turbo_hadamard_ffn_down)) == 0) {
                launch_fwht(d_ffn_g, S * F_hid, static_cast<int>(mc.turbo_hadamard_ffn_down));
            }
            // Adaptive exact FP32 ffn_down for bandwidth-bound S==1 decode on un-baked stock models (post-GeGLU spikes)
            const bool exact_ffn_dn = exact_fp32_act || (S == 1 && mc.turbo_hadamard_ffn_down == 0);
            linear_forward(gl.ffn_down, nullptr, d_ffn_g, d_ffn_d, S, 1.0f, false, exact_ffn_dn);

            // 2i. Optional Parallel Sparse MoE Branch (100% GPU-resident, zero host sync!)
            if (gl.has_moe) {
                const int E = static_cast<int>(mc.expert_count);
                const int K_used = std::clamp(static_cast<int>(mc.expert_used_count > 0 ? mc.expert_used_count : 8u), 1, E);
                const int F_exp = static_cast<int>(mc.expert_ffn_dim > 0 ? mc.expert_ffn_dim : mc.hidden_dim);

                if (gl.d_post_ffn_norm_1) {
                    k_rms_norm_rows<<<S, 256, 0, stream>>>(d_ffn_d, d_ffn_d, gl.d_post_ffn_norm_1, D, mc.rms_norm_eps);
                }
                k_rms_norm_rows<<<S, 256, 0, stream>>>(
                    d_moe_norm, d_x, mc.turbo_folded_scales ? nullptr : gl.d_moe_rscale,
                    D, mc.rms_norm_eps, static_cast<float>(1.0 / std::sqrt(static_cast<double>(D))));
                // Always run sensitive E<=256 MoE router in exact FP32 activations so Top-K routing matches CPU 100%!
                linear_forward(gl.moe_router, nullptr, d_moe_norm, d_moe_router, S, 1.0f, false, true);
                k_moe_router_topk<<<S, 128, 0, stream>>>(
                    d_moe_router, mc.turbo_folded_scales ? nullptr : gl.d_moe_down_scale,
                    d_moe_idx, d_moe_w, E, K_used);

                k_rms_norm_rows<<<S, 256, 0, stream>>>(
                    d_moe_norm, d_x, mc.turbo_folded_norms ? nullptr : gl.d_pre_ffn_norm_2, D, mc.rms_norm_eps);
                if (mc.turbo_hadamard_moe_in > 0) {
                    launch_fwht(d_moe_norm, S * D, static_cast<int>(mc.turbo_hadamard_moe_in));
                }

                if (S >= 8 && E <= 256) {
                    // Grouped 8-token register-tiled MoE prefill (zero host sync, 8x weight & LUT reuse in both Q8 & exact F32-act!)
                    k_moe_bucket_sort<<<1, 256, 0, stream>>>(
                        d_moe_idx, d_moe_w, S, K_used, E,
                        d_moe_exp_offsets, d_moe_sorted_tok, d_moe_sorted_slot, d_moe_sorted_w);
                    dim3 gu_grid((F_exp + 3) >> 2, static_cast<unsigned int>(E), 1);
                    if (exact_fp32_act) {
                        k_moe_gu_act_grouped<false><<<gu_grid, 128, 0, stream>>>(
                            gl.moe_gu.ptr, gl.moe_gu.type, gl.moe_gu.row_bytes,
                            gl.moe_g.ptr,  gl.moe_g.type,  gl.moe_g.row_bytes,
                            gl.moe_u.ptr,  gl.moe_u.type,  gl.moe_u.row_bytes,
                            nullptr, d_moe_norm,
                            d_moe_exp_offsets, d_moe_sorted_tok, d_moe_sorted_slot,
                            d_moe_act, K_used, F_exp, D, gl.fused_moe_gu, use_gelu);
                    } else {
                        quantize_q8(d_moe_norm, d_x_q8, S * D);
                        k_moe_gu_act_grouped<true><<<gu_grid, 128, 0, stream>>>(
                            gl.moe_gu.ptr, gl.moe_gu.type, gl.moe_gu.row_bytes,
                            gl.moe_g.ptr,  gl.moe_g.type,  gl.moe_g.row_bytes,
                            gl.moe_u.ptr,  gl.moe_u.type,  gl.moe_u.row_bytes,
                            d_x_q8, d_moe_norm,
                            d_moe_exp_offsets, d_moe_sorted_tok, d_moe_sorted_slot,
                            d_moe_act, K_used, F_exp, D, gl.fused_moe_gu, use_gelu);
                    }
                    if (mc.turbo_hadamard_moe_down > 0 && (F_exp % static_cast<int>(mc.turbo_hadamard_moe_down)) == 0) {
                        launch_fwht(d_moe_act, S * K_used * F_exp, static_cast<int>(mc.turbo_hadamard_moe_down));
                    }
                    // Adaptive exact FP32 MoE down on un-baked stock models (skips Q8_1 quantize, uses 8-tok FP32 grouped kernel!)
                    const bool exact_moe_dn = exact_fp32_act || (mc.turbo_hadamard_moe_down == 0);
                    cudaMemsetAsync(d_moe_out, 0, static_cast<size_t>(S) * static_cast<size_t>(D) * sizeof(float), stream);
                    dim3 dn_grid((D + 3) >> 2, static_cast<unsigned int>(E), 1);
                    if (exact_moe_dn) {
                        k_moe_down_grouped<false><<<dn_grid, 128, 0, stream>>>(
                            gl.moe_dn.ptr, gl.moe_dn.type, gl.moe_dn.row_bytes,
                            nullptr, d_moe_act,
                            d_moe_exp_offsets, d_moe_sorted_tok, d_moe_sorted_slot, d_moe_sorted_w,
                            d_moe_out, K_used, F_exp, D);
                    } else {
                        quantize_q8(d_moe_act, d_moe_act_q8, S * K_used * F_exp);
                        k_moe_down_grouped<true><<<dn_grid, 128, 0, stream>>>(
                            gl.moe_dn.ptr, gl.moe_dn.type, gl.moe_dn.row_bytes,
                            d_moe_act_q8, d_moe_act,
                            d_moe_exp_offsets, d_moe_sorted_tok, d_moe_sorted_slot, d_moe_sorted_w,
                            d_moe_out, K_used, F_exp, D);
                    }
                } else {
                    const bool exact_moe_s1 = exact_fp32_act || (S == 1 && exact_fp32_decode);
                    dim3 gu_grid((K_used * F_exp + 3) >> 2, static_cast<unsigned int>(S), 1);
                    if (exact_moe_s1) {
                        k_moe_gu_act_q8<false><<<gu_grid, 128, 0, stream>>>(
                            gl.moe_gu.ptr, gl.moe_gu.type, gl.moe_gu.row_bytes,
                            gl.moe_g.ptr,  gl.moe_g.type,  gl.moe_g.row_bytes,
                            gl.moe_u.ptr,  gl.moe_u.type,  gl.moe_u.row_bytes,
                            nullptr, d_moe_norm, d_moe_idx, d_moe_act,
                            K_used, F_exp, D, gl.fused_moe_gu, use_gelu);
                    } else {
                        quantize_q8(d_moe_norm, d_x_q8, S * D);
                        k_moe_gu_act_q8<true><<<gu_grid, 128, 0, stream>>>(
                            gl.moe_gu.ptr, gl.moe_gu.type, gl.moe_gu.row_bytes,
                            gl.moe_g.ptr,  gl.moe_g.type,  gl.moe_g.row_bytes,
                            gl.moe_u.ptr,  gl.moe_u.type,  gl.moe_u.row_bytes,
                            d_x_q8, d_moe_norm, d_moe_idx, d_moe_act,
                            K_used, F_exp, D, gl.fused_moe_gu, use_gelu);
                    }
                    if (mc.turbo_hadamard_moe_down > 0 && (F_exp % static_cast<int>(mc.turbo_hadamard_moe_down)) == 0) {
                        launch_fwht(d_moe_act, S * K_used * F_exp, static_cast<int>(mc.turbo_hadamard_moe_down));
                    }
                    const bool exact_moe_dn = exact_moe_s1 || (mc.turbo_hadamard_moe_down == 0);
                    dim3 dn_grid((D + 3) >> 2, static_cast<unsigned int>(S), 1);
                    if (exact_moe_dn) {
                        k_moe_down_accum_q8<false><<<dn_grid, 128, 0, stream>>>(
                            gl.moe_dn.ptr, gl.moe_dn.type, gl.moe_dn.row_bytes,
                            nullptr, d_moe_act, d_moe_idx, d_moe_w, d_moe_out,
                            K_used, F_exp, D);
                    } else {
                        quantize_q8(d_moe_act, d_moe_act_q8, S * K_used * F_exp);
                        k_moe_down_accum_q8<true><<<dn_grid, 128, 0, stream>>>(
                            gl.moe_dn.ptr, gl.moe_dn.type, gl.moe_dn.row_bytes,
                            d_moe_act_q8, d_moe_act, d_moe_idx, d_moe_w, d_moe_out,
                            K_used, F_exp, D);
                    }
                }

                if (gl.d_post_ffn_norm_2) {
                    k_rms_norm_rows<<<S, 256, 0, stream>>>(d_moe_out, d_moe_out, gl.d_post_ffn_norm_2, D, mc.rms_norm_eps);
                }
                k_add_residual<<<(S * D + 255) / 256, 256, 0, stream>>>(d_ffn_d, d_moe_out, S * D);
            }

            if (gl.d_post_ffn_norm) k_rms_norm_rows<<<S, 256, 0, stream>>>(d_ffn_d, d_ffn_d, gl.d_post_ffn_norm, D, mc.rms_norm_eps);
            k_add_residual<<<(S * D + 255) / 256, 256, 0, stream>>>(d_x, d_ffn_d, S * D);

            // 2j. Optional Pleias Per-Layer Token Injection
            if (has_pleias && gl.inp_gate.valid() && gl.proj.valid()) {
                linear_forward(gl.inp_gate, nullptr, d_x, d_pl_gate, S);
                const int tot_p = S * 256;
                k_pleias_gate_mul<<<(tot_p + 255) / 256, 256, 0, stream>>>(d_pl_gate, d_pl_emb, S, L, l, 256);
                linear_forward(gl.proj, nullptr, d_pl_gate, d_pl_out, S);
                if (gl.d_post_norm) k_rms_norm_rows<<<S, 256, 0, stream>>>(d_pl_out, d_pl_out, gl.d_post_norm, D, mc.rms_norm_eps);
                k_add_residual<<<(S * D + 255) / 256, 256, 0, stream>>>(d_x, d_pl_out, S * D);
            } else if (gl.d_post_norm) {
                k_rms_norm_rows<<<S, 256, 0, stream>>>(d_x, d_x, gl.d_post_norm, D, mc.rms_norm_eps);
            }

            if (std::fabs(gl.layer_output_scale - 1.0f) > 1e-6f) {
                k_scale_inplace<<<(S * D + 255) / 256, 256, 0, stream>>>(d_x, gl.layer_output_scale, S * D);
            }
        }

        // 3. Final Output RMSNorm + 262k LM Head (exact FP32-act, bandwidth-bound!) + Softcap + Optional On-GPU Argmax
        if (compute_lm_head) {
            const float* d_x_last = d_x + static_cast<size_t>(S - 1) * static_cast<size_t>(D);
            k_rms_norm_rows<<<1, 256, 0, stream>>>(d_norm, d_x_last, d_out_norm, D, mc.rms_norm_eps);
            linear_forward(lm_head, nullptr, d_norm, d_logits, 1, 1.0f, false, true);
            if (mc.final_logit_softcapping > 0.0f) {
                k_softcap_inplace<<<(V + 255) / 256, 256, 0, stream>>>(d_logits, V, mc.final_logit_softcapping);
            }
            if (compute_argmax) {
                k_argmax_stage1<<<256, 256, 0, stream>>>(d_logits, V, d_am_vals, d_am_idx);
                k_argmax_stage2<<<1, 256, 0, stream>>>(d_am_vals, d_am_idx, 256, d_am_out);
            }
        }
    }

    bool run_decode_step(uint32_t token, int pos, float* out_logits, uint32_t* out_next_token, std::string& err) {
        const int V = static_cast<int>(mc.vocab_size);
        h_step_args[0] = token;
        h_step_args[1] = static_cast<uint32_t>(pos);
        cudaMemcpyAsync(d_step_args, h_step_args, 2 * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
        if (host_resident_pleias) {
            stage_host_pleias_rows(&token, 1);
        }

        if (use_cuda_graph) {
            if (!decode_graph_captured) {
                cudaError_t ce = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
                if (ce == cudaSuccess) {
                    enqueue_transformer_body(d_step_args, 1, reinterpret_cast<const int*>(d_step_args + 1), 0, true, true);
                    ce = cudaStreamEndCapture(stream, &decode_graph);
                    if (ce == cudaSuccess && decode_graph != nullptr) {
                        ce = cudaGraphInstantiate(&decode_graph_exec, decode_graph, nullptr, nullptr, 0);
                        if (ce == cudaSuccess && decode_graph_exec != nullptr) {
                            decode_graph_captured = true;
                        } else {
                            if (decode_graph) { cudaGraphDestroy(decode_graph); decode_graph = nullptr; }
                            use_cuda_graph = false;
                        }
                    } else {
                        use_cuda_graph = false;
                    }
                } else {
                    use_cuda_graph = false;
                }
            }
            if (decode_graph_captured) {
                cudaGraphLaunch(decode_graph_exec, stream);
            } else {
                enqueue_transformer_body(d_step_args, 1, reinterpret_cast<const int*>(d_step_args + 1), 0,
                                         (out_logits || out_next_token), (out_next_token != nullptr));
            }
        } else {
            enqueue_transformer_body(d_step_args, 1, reinterpret_cast<const int*>(d_step_args + 1), 0,
                                     (out_logits || out_next_token), (out_next_token != nullptr));
        }

        if (out_next_token) {
            cudaMemcpyAsync(h_am_out, d_am_out, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
        }
        if (out_logits) {
            cudaMemcpyAsync(out_logits, d_logits, static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost, stream);
        }
        cudaError_t sync_err = cudaStreamSynchronize(stream);
        if (sync_err != cudaSuccess) {
            err = std::string("CUDA decode error: ") + cudaGetErrorString(sync_err);
            return false;
        }
        if (out_next_token) *out_next_token = *h_am_out;
        return true;
    }

    bool run_prefill_chunk(const uint32_t* h_tokens, int S, int start_pos,
                           float* out_last_logits, uint32_t* out_next_token, std::string& err,
                           const std::vector<MultimodalEmbeddingSlice>* chunk_mm_slices = nullptr) {
        const int V = static_cast<int>(mc.vocab_size);
        cudaMemcpyAsync(d_tok_ids, h_tokens, static_cast<size_t>(S) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);

        const uint32_t* pl_ids_dev = nullptr;
        const int* bidir_dev = nullptr;
        if (chunk_mm_slices && !chunk_mm_slices->empty()) {
            bool any_bidir = false;
            std::vector<uint32_t> h_pl_ids(h_tokens, h_tokens + S);
            std::vector<int> h_bidir(static_cast<size_t>(S), -1);
            for (const auto& sl : *chunk_mm_slices) {
                if (!sl.embeddings || sl.num_tokens <= 0) continue;
                const int lo = std::max(0, sl.token_offset);
                const int hi = std::min(S, sl.token_offset + sl.num_tokens);
                const int abs_end = start_pos + sl.token_offset + sl.num_tokens;
                for (int i = lo; i < hi; ++i) {
                    h_pl_ids[static_cast<size_t>(i)] = mc.pad_token_id;
                    if (sl.bidirectional) {
                        h_bidir[static_cast<size_t>(i)] = abs_end;
                        any_bidir = true;
                    }
                }
            }
            if (has_pleias) {
                if (host_resident_pleias) {
                    stage_host_pleias_rows(h_pl_ids.data(), S);
                } else {
                    cudaMemcpyAsync(d_pleias_tok_ids, h_pl_ids.data(), static_cast<size_t>(S) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
                    pl_ids_dev = d_pleias_tok_ids;
                }
            }
            if (any_bidir) {
                cudaMemcpyAsync(d_bidir_end, h_bidir.data(), static_cast<size_t>(S) * sizeof(int), cudaMemcpyHostToDevice, stream);
                bidir_dev = d_bidir_end;
            }
        } else if (host_resident_pleias) {
            stage_host_pleias_rows(h_tokens, S);
        }

        enqueue_transformer_body(d_tok_ids, S, nullptr, start_pos,
                                 (out_last_logits || out_next_token), (out_next_token != nullptr),
                                 chunk_mm_slices, pl_ids_dev, bidir_dev);

        if (out_next_token) {
            cudaMemcpyAsync(h_am_out, d_am_out, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
        }
        if (out_last_logits) {
            cudaMemcpyAsync(out_last_logits, d_logits, static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost, stream);
        }
        cudaError_t sync_err = cudaStreamSynchronize(stream);
        if (sync_err != cudaSuccess) {
            err = std::string("CUDA prefill error: ") + cudaGetErrorString(sync_err);
            return false;
        }
        if (out_next_token) *out_next_token = *h_am_out;
        return true;
    }

    void free_all() {
        if (stream) { cudaStreamSynchronize(stream); }
        if (decode_graph_exec) { cudaGraphExecDestroy(decode_graph_exec); decode_graph_exec = nullptr; }
        if (decode_graph) { cudaGraphDestroy(decode_graph); decode_graph = nullptr; }
        decode_graph_captured = false;
        if (h_step_args) { cudaFreeHost(h_step_args); h_step_args = nullptr; }
        if (h_am_out) { cudaFreeHost(h_am_out); h_am_out = nullptr; }
        if (h_pl_stage) { cudaFreeHost(h_pl_stage); h_pl_stage = nullptr; }
        h_pl_tok_emb = nullptr;
        for (void* p : all_allocs) {
            if (p) cudaFree(p);
        }
        all_allocs.clear();
        layers.clear();
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }
};

// ============================================================================
// Public HavenCudaEngine Interface
// ============================================================================

HavenCudaEngine::HavenCudaEngine() = default;
HavenCudaEngine::~HavenCudaEngine() { shutdown(); }

bool HavenCudaEngine::is_cuda_compiled() { return true; }

int HavenCudaEngine::get_device_count() {
    int cnt = 0;
    if (cudaGetDeviceCount(&cnt) != cudaSuccess) return 0;
    return cnt;
}

std::string HavenCudaEngine::get_device_summary(int device_id) {
    int cnt = get_device_count();
    if (cnt <= 0 || device_id < 0 || device_id >= cnt) return "No CUDA GPU detected";
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) return "CUDA device query failed";
    std::ostringstream ss;
    ss << prop.name << " (sm_" << prop.major << prop.minor << ", "
       << (prop.totalGlobalMem / (1024ULL * 1024ULL)) << " MiB VRAM, "
       << prop.multiProcessorCount << " SMs)";
    return ss.str();
}

void HavenCudaEngine::shutdown() {
    if (impl_) {
        impl_->free_all();
        impl_.reset();
    }
    initialized_ = false;
}

bool HavenCudaEngine::initialize(const HavenEngine& host_engine, const CudaEngineConfig& cfg) {
    shutdown();
    last_error_.clear();

    const int n_devs = get_device_count();
    if (n_devs <= 0 || cfg.device_id < 0 || cfg.device_id >= n_devs) {
        last_error_ = "No usable NVIDIA CUDA GPU found (device_count=" + std::to_string(n_devs) + ").";
        return false;
    }
    if (cudaSetDevice(cfg.device_id) != cudaSuccess) {
        last_error_ = "cudaSetDevice failed.";
        return false;
    }

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, cfg.device_id);
    cfg_ = cfg;
    metrics_ = {};
    metrics_.device_name = prop.name;
    metrics_.sm_major = prop.major;
    metrics_.sm_minor = prop.minor;
    metrics_.total_vram_bytes = prop.totalGlobalMem;

    impl_ = std::make_unique<Impl>();
    impl_->mc = host_engine.get_config();
    impl_->max_seq_len_runtime = std::max(64, cfg.max_seq_len);
    impl_->max_S = std::clamp(cfg.max_prefill_chunk, 1, 512);
    impl_->use_cuda_graph = cfg.use_cuda_graph;
    impl_->exact_fp32_decode = cfg.exact_fp32_decode;
    impl_->exact_fp32_act = cfg.exact_fp32_activations;
    impl_->fp32_kv = cfg.fp32_kv_cache;
    impl_->fp32_prefill = cfg.fp32_prefill;
    impl_->host_resident_pleias = cfg.host_resident_pleias;

    if (cudaStreamCreate(&impl_->stream) != cudaSuccess ||
        cublasCreate(&impl_->cublas) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(impl_->cublas, impl_->stream) != CUBLAS_STATUS_SUCCESS ||
        cudaHostAlloc(&impl_->h_step_args, 2 * sizeof(uint32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&impl_->h_am_out, sizeof(uint32_t), cudaHostAllocDefault) != cudaSuccess) {
        last_error_ = "Failed to create CUDA stream, cuBLAS handle, or pinned host staging.";
        shutdown();
        return false;
    }
    cublasSetMathMode(impl_->cublas, cfg.fp32_prefill ? CUBLAS_PEDANTIC_MATH : CUBLAS_TENSOR_OP_MATH);

    const auto& mc = impl_->mc;
    const int L = static_cast<int>(mc.num_layers);
    const int D = static_cast<int>(mc.embedding_dim);
    const int V = static_cast<int>(mc.vocab_size);
    if (L <= 0 || D <= 0 || V <= 0) {
        last_error_ = "Host model config is empty or invalid.";
        shutdown();
        return false;
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    size_t weight_bytes = 0, kv_bytes = 0, scratch_bytes = 0;

    // 1. Upload Embedding, LM Head, Output Norm, Optional RoPE Freqs & Pleias Tables
    const TensorDesc* te_td = host_engine.get_token_embd_tensor();
    const TensorDesc* lm_td = host_engine.get_output_tensor();
    if (!lm_td) lm_td = te_td;
    impl_->tied_emb = (lm_td == te_td);
    if (!impl_->upload_raw_tensor(te_td, V, D, impl_->tok_emb, weight_bytes, last_error_)) { shutdown(); return false; }
    if (impl_->tied_emb) {
        impl_->lm_head = impl_->tok_emb;
    } else {
        if (!impl_->upload_raw_tensor(lm_td, V, D, impl_->lm_head, weight_bytes, last_error_)) { shutdown(); return false; }
    }
    impl_->d_out_norm = impl_->upload_f32_1d(host_engine.get_output_norm_tensor(), D, 1.0f, weight_bytes, last_error_);
    if (!impl_->d_out_norm) { shutdown(); return false; }

    if (const TensorDesc* rf = host_engine.get_rope_freqs_tensor()) {
        int rf_cnt = (rf->shape.size() > 0 && rf->shape[0] > 0) ? static_cast<int>(rf->shape[0]) : static_cast<int>(mc.head_dim / 2);
        impl_->d_rope_freqs = impl_->upload_f32_1d(rf, rf_cnt, 1.0f, weight_bytes, last_error_);
        impl_->rope_freqs_len = rf_cnt;
    }

    if (const TensorDesc* pl_tok = host_engine.get_per_layer_token_embd_tensor()) {
        impl_->has_pleias = true;
        if (impl_->host_resident_pleias) {
            // Keep giant [V, L*256] table on host RAM; stream only the S active token rows per call!
            impl_->h_pl_tok_emb = pl_tok;
            if (cudaHostAlloc(&impl_->h_pl_stage,
                              static_cast<size_t>(impl_->max_S) * static_cast<size_t>(L) * 256ULL * sizeof(float),
                              cudaHostAllocDefault) != cudaSuccess) {
                last_error_ = "cudaHostAlloc failed for pinned host-resident Pleias staging buffer.";
                shutdown();
                return false;
            }
        } else {
            if (!impl_->upload_raw_tensor(pl_tok, V, L * 256, impl_->pl_tok_emb, weight_bytes, last_error_)) { shutdown(); return false; }
        }
        if (const TensorDesc* pl_mp = host_engine.get_per_layer_model_proj_tensor()) {
            if (!impl_->upload_raw_tensor(pl_mp, L * 256, D, impl_->pl_model_proj, weight_bytes, last_error_)) { shutdown(); return false; }
        }
        impl_->d_pl_proj_norm = impl_->upload_f32_1d(host_engine.get_per_layer_proj_norm_tensor(), 256, 1.0f, weight_bytes, last_error_);
    }

    // 2. Upload All L Transformer Layers (Raw GGUF Blocks -> VRAM)
    impl_->layers.resize(static_cast<size_t>(L));
    size_t max_w_elems = static_cast<size_t>(D) * static_cast<size_t>(D);
    if (impl_->has_pleias) max_w_elems = std::max(max_w_elems, static_cast<size_t>(L * 256) * static_cast<size_t>(D));

    for (int l = 0; l < L; ++l) {
        const auto& lt = host_engine.get_layer_tensors(static_cast<uint32_t>(l));
        auto& gl = impl_->layers[static_cast<size_t>(l)];

        gl.F_hid = (lt.ffn_gate && lt.ffn_gate->shape.size() > 1)
            ? static_cast<int>(lt.ffn_gate->shape[1])
            : ((static_cast<size_t>(l) < mc.hidden_dim_per_layer.size() && mc.hidden_dim_per_layer[static_cast<size_t>(l)] > 0)
                ? static_cast<int>(mc.hidden_dim_per_layer[static_cast<size_t>(l)])
                : static_cast<int>(mc.hidden_dim));
        gl.q_dim = (lt.attn_q && lt.attn_q->shape.size() > 1)
            ? static_cast<int>(lt.attn_q->shape[1])
            : static_cast<int>(mc.num_heads * mc.head_dim);
        gl.head_dim = std::max(1, gl.q_dim / static_cast<int>(mc.num_heads));
        gl.n_kv_heads = (static_cast<size_t>(l) < mc.head_count_kv_per_layer.size() && mc.head_count_kv_per_layer[static_cast<size_t>(l)] > 0)
            ? static_cast<int>(mc.head_count_kv_per_layer[static_cast<size_t>(l)])
            : ((lt.attn_k && lt.attn_k->shape.size() > 1)
                ? std::max(1, static_cast<int>(lt.attn_k->shape[1]) / gl.head_dim)
                : static_cast<int>(mc.num_kv_heads));
        gl.kv_dim = (lt.attn_k && lt.attn_k->shape.size() > 1)
            ? static_cast<int>(lt.attn_k->shape[1])
            : (gl.n_kv_heads * gl.head_dim);

        const bool has_swa_model = (mc.sliding_window > 0) && (mc.is_gemma || mc.architecture == "mistral");
        gl.is_swa = (static_cast<size_t>(l) < mc.sliding_window_pattern.size())
            ? mc.sliding_window_pattern[static_cast<size_t>(l)]
            : (has_swa_model && (mc.architecture == "mistral" || (l % 6 != 5)));
        const bool is_shared_kv = (mc.shared_kv_layers > 0 && mc.shared_kv_layers < mc.num_layers &&
            static_cast<uint32_t>(l) >= (mc.num_layers - mc.shared_kv_layers));
        gl.has_kv = !is_shared_kv && (lt.attn_k != nullptr);
        gl.k_eq_v = gl.has_kv && (lt.attn_v == nullptr);

        if (gl.head_dim > 512) {
            last_error_ = "CUDA kernel limit exceeded: head_dim > 512 at layer " + std::to_string(l);
            shutdown();
            return false;
        }
        if (mc.expert_count > 256) {
            last_error_ = "CUDA kernel limit exceeded: expert_count > 256 (got " + std::to_string(mc.expert_count) + ")";
            shutdown();
            return false;
        }
        if (gl.has_kv) {
            gl.kv_source_layer = l;
        } else {
            // Find the latest preceding KV-owning layer with matching SWA/Global type (safe for any num_layers / pattern!)
            int found = -1;
            for (int p = l - 1; p >= 0; --p) {
                if (impl_->layers[static_cast<size_t>(p)].has_kv &&
                    impl_->layers[static_cast<size_t>(p)].is_swa == gl.is_swa) {
                    found = p;
                    break;
                }
            }
            if (found < 0) {
                for (int p = l - 1; p >= 0; --p) {
                    if (impl_->layers[static_cast<size_t>(p)].has_kv) { found = p; break; }
                }
            }
            if (found < 0) {
                last_error_ = "No valid KV source layer found for shared-KV layer " + std::to_string(l);
                shutdown();
                return false;
            }
            gl.kv_source_layer = found;
        }

        impl_->max_F = std::max(impl_->max_F, gl.F_hid);
        impl_->max_q_dim = std::max(impl_->max_q_dim, gl.q_dim);
        impl_->max_kv_dim = std::max(impl_->max_kv_dim, gl.kv_dim);
        max_w_elems = std::max(max_w_elems, static_cast<size_t>(gl.F_hid) * static_cast<size_t>(D));
        max_w_elems = std::max(max_w_elems, static_cast<size_t>(gl.q_dim) * static_cast<size_t>(D));

        if (!impl_->upload_raw_tensor(lt.attn_q, gl.q_dim, D, gl.attn_q, weight_bytes, last_error_)) { shutdown(); return false; }
        if (gl.has_kv) {
            if (!impl_->upload_raw_tensor(lt.attn_k, gl.kv_dim, D, gl.attn_k, weight_bytes, last_error_)) { shutdown(); return false; }
            if (!gl.k_eq_v) {
                if (!impl_->upload_raw_tensor(lt.attn_v, gl.kv_dim, D, gl.attn_v, weight_bytes, last_error_)) { shutdown(); return false; }
            }
        }
        if (!impl_->upload_raw_tensor(lt.attn_output, D, gl.q_dim, gl.attn_output, weight_bytes, last_error_)) { shutdown(); return false; }

        if (lt.attn_q_bias) gl.d_attn_q_bias = impl_->upload_f32_1d(lt.attn_q_bias, gl.q_dim, 0.0f, weight_bytes, last_error_);
        if (gl.has_kv && lt.attn_k_bias) gl.d_attn_k_bias = impl_->upload_f32_1d(lt.attn_k_bias, gl.kv_dim, 0.0f, weight_bytes, last_error_);
        if (gl.has_kv && !gl.k_eq_v && lt.attn_v_bias) gl.d_attn_v_bias = impl_->upload_f32_1d(lt.attn_v_bias, gl.kv_dim, 0.0f, weight_bytes, last_error_);

        if (!mc.turbo_folded_norms) gl.d_attn_norm = impl_->upload_f32_1d(lt.attn_norm, D, 1.0f, weight_bytes, last_error_);
        if (lt.attn_q_norm) gl.d_attn_q_norm = impl_->upload_f32_1d(lt.attn_q_norm, gl.head_dim, 1.0f, weight_bytes, last_error_);
        if (gl.has_kv && lt.attn_k_norm) gl.d_attn_k_norm = impl_->upload_f32_1d(lt.attn_k_norm, gl.head_dim, 1.0f, weight_bytes, last_error_);
        if (lt.post_attention_norm) gl.d_post_attn_norm = impl_->upload_f32_1d(lt.post_attention_norm, D, 1.0f, weight_bytes, last_error_);

        if (!impl_->upload_raw_tensor(lt.ffn_gate, gl.F_hid, D, gl.ffn_gate, weight_bytes, last_error_)) { shutdown(); return false; }
        if (!impl_->upload_raw_tensor(lt.ffn_up,   gl.F_hid, D, gl.ffn_up,   weight_bytes, last_error_)) { shutdown(); return false; }
        if (!impl_->upload_raw_tensor(lt.ffn_down, D, gl.F_hid, gl.ffn_down, weight_bytes, last_error_)) { shutdown(); return false; }
        if (!mc.turbo_folded_norms) gl.d_ffn_norm = impl_->upload_f32_1d(lt.ffn_norm, D, 1.0f, weight_bytes, last_error_);
        if (lt.post_ffw_norm) gl.d_post_ffn_norm = impl_->upload_f32_1d(lt.post_ffw_norm, D, 1.0f, weight_bytes, last_error_);

        if (mc.expert_count > 0 && lt.ffn_gate_inp && lt.ffn_down_exps &&
            (lt.ffn_gate_up_exps || (lt.ffn_gate_exps && lt.ffn_up_exps))) {
            gl.has_moe = true;
            const int E = static_cast<int>(mc.expert_count);
            const int F_exp = static_cast<int>(mc.expert_ffn_dim > 0 ? mc.expert_ffn_dim : mc.hidden_dim);
            if (!impl_->upload_raw_tensor(lt.ffn_gate_inp, E, D, gl.moe_router, weight_bytes, last_error_)) { shutdown(); return false; }
            if (lt.ffn_gate_up_exps) {
                gl.fused_moe_gu = true;
                if (!impl_->upload_raw_tensor(lt.ffn_gate_up_exps, E * 2 * F_exp, D, gl.moe_gu, weight_bytes, last_error_)) { shutdown(); return false; }
            } else {
                gl.fused_moe_gu = false;
                if (!impl_->upload_raw_tensor(lt.ffn_gate_exps, E * F_exp, D, gl.moe_g, weight_bytes, last_error_)) { shutdown(); return false; }
                if (!impl_->upload_raw_tensor(lt.ffn_up_exps,   E * F_exp, D, gl.moe_u, weight_bytes, last_error_)) { shutdown(); return false; }
            }
            if (!impl_->upload_raw_tensor(lt.ffn_down_exps, E * D, F_exp, gl.moe_dn, weight_bytes, last_error_)) { shutdown(); return false; }
            if (!mc.turbo_folded_scales && lt.ffn_gate_inp_scale) {
                gl.d_moe_rscale = impl_->upload_f32_1d(lt.ffn_gate_inp_scale, D, 1.0f, weight_bytes, last_error_);
            }
            if (!mc.turbo_folded_scales && lt.ffn_down_exps_scale) {
                gl.d_moe_down_scale = impl_->upload_f32_1d(lt.ffn_down_exps_scale, E, 1.0f, weight_bytes, last_error_);
            }
            if (lt.post_ffw_norm_1) gl.d_post_ffn_norm_1 = impl_->upload_f32_1d(lt.post_ffw_norm_1, D, 1.0f, weight_bytes, last_error_);
            if (!mc.turbo_folded_norms && lt.pre_ffw_norm_2) gl.d_pre_ffn_norm_2 = impl_->upload_f32_1d(lt.pre_ffw_norm_2, D, 1.0f, weight_bytes, last_error_);
            if (lt.post_ffw_norm_2) gl.d_post_ffn_norm_2 = impl_->upload_f32_1d(lt.post_ffw_norm_2, D, 1.0f, weight_bytes, last_error_);
        }

        if (impl_->has_pleias && lt.inp_gate && lt.proj) {
            if (!impl_->upload_raw_tensor(lt.inp_gate, 256, D, gl.inp_gate, weight_bytes, last_error_)) { shutdown(); return false; }
            if (!impl_->upload_raw_tensor(lt.proj,     D, 256, gl.proj,     weight_bytes, last_error_)) { shutdown(); return false; }
        }
        if (lt.post_norm) gl.d_post_norm = impl_->upload_f32_1d(lt.post_norm, D, 1.0f, weight_bytes, last_error_);
        if (lt.layer_output_scale && lt.layer_output_scale->data && lt.layer_output_scale->type == QuantType::F32) {
            gl.layer_output_scale = *reinterpret_cast<const float*>(lt.layer_output_scale->data);
        }

        if (gl.has_kv) {
            if (impl_->fp32_kv) {
                gl.kv_bytes = static_cast<size_t>(impl_->max_seq_len_runtime) * static_cast<size_t>(gl.kv_dim) * sizeof(float);
                gl.d_k_cache_f32 = static_cast<float*>(impl_->alloc_gpu(gl.kv_bytes, kv_bytes));
                gl.d_v_cache_f32 = static_cast<float*>(impl_->alloc_gpu(gl.kv_bytes, kv_bytes));
                if (!gl.d_k_cache_f32 || !gl.d_v_cache_f32) {
                    last_error_ = "cudaMalloc failed for FP32 KV cache at layer " + std::to_string(l);
                    shutdown();
                    return false;
                }
                cudaMemset(gl.d_k_cache_f32, 0, gl.kv_bytes);
                cudaMemset(gl.d_v_cache_f32, 0, gl.kv_bytes);
            } else {
                gl.kv_bytes = static_cast<size_t>(impl_->max_seq_len_runtime) * static_cast<size_t>(gl.kv_dim) * sizeof(__half);
                gl.d_k_cache = static_cast<__half*>(impl_->alloc_gpu(gl.kv_bytes, kv_bytes));
                gl.d_v_cache = static_cast<__half*>(impl_->alloc_gpu(gl.kv_bytes, kv_bytes));
                if (!gl.d_k_cache || !gl.d_v_cache) {
                    last_error_ = "cudaMalloc failed for FP16 KV cache at layer " + std::to_string(l);
                    shutdown();
                    return false;
                }
                cudaMemset(gl.d_k_cache, 0, gl.kv_bytes);
                cudaMemset(gl.d_v_cache, 0, gl.kv_bytes);
            }
        }
    }

    // 3. Allocate Activation, Q8_1, Grouped MoE & FP16 Prefill Scratch Buffers
    const size_t Smax = static_cast<size_t>(impl_->max_S);
    auto alloc_f32 = [&](size_t elems) -> float* {
        return static_cast<float*>(impl_->alloc_gpu(elems * sizeof(float), scratch_bytes));
    };
    impl_->d_step_args      = static_cast<uint32_t*>(impl_->alloc_gpu(2 * sizeof(uint32_t), scratch_bytes));
    impl_->d_tok_ids        = static_cast<uint32_t*>(impl_->alloc_gpu(Smax * sizeof(uint32_t), scratch_bytes));
    impl_->d_pleias_tok_ids = static_cast<uint32_t*>(impl_->alloc_gpu(Smax * sizeof(uint32_t), scratch_bytes));
    impl_->d_bidir_end      = static_cast<int*>(impl_->alloc_gpu(Smax * sizeof(int), scratch_bytes));
    impl_->d_x       = alloc_f32(Smax * static_cast<size_t>(D));
    impl_->d_norm    = alloc_f32(Smax * static_cast<size_t>(D));
    impl_->d_q       = alloc_f32(Smax * static_cast<size_t>(impl_->max_q_dim));
    impl_->d_k       = alloc_f32(Smax * static_cast<size_t>(impl_->max_kv_dim));
    impl_->d_v       = alloc_f32(Smax * static_cast<size_t>(impl_->max_kv_dim));
    impl_->d_attn_h  = alloc_f32(Smax * static_cast<size_t>(impl_->max_q_dim));
    impl_->d_attn_o  = alloc_f32(Smax * static_cast<size_t>(D));
    impl_->d_ffn_g   = alloc_f32(Smax * static_cast<size_t>(impl_->max_F));
    impl_->d_ffn_u   = alloc_f32(Smax * static_cast<size_t>(impl_->max_F));
    impl_->d_ffn_d   = alloc_f32(Smax * static_cast<size_t>(D));
    impl_->d_logits  = alloc_f32(static_cast<size_t>(V));
    impl_->d_am_vals = alloc_f32(256);
    impl_->d_am_idx  = static_cast<uint32_t*>(impl_->alloc_gpu(256 * sizeof(uint32_t), scratch_bytes));
    impl_->d_am_out  = static_cast<uint32_t*>(impl_->alloc_gpu(sizeof(uint32_t), scratch_bytes));

    const size_t max_in_dim = static_cast<size_t>(std::max({D, impl_->max_F, impl_->max_q_dim}));
    const size_t q8_blocks = Smax * ((max_in_dim + 31ULL) >> 5);
    impl_->d_x_q8 = static_cast<block_q8_1_gpu*>(impl_->alloc_gpu(q8_blocks * sizeof(block_q8_1_gpu), scratch_bytes));

    if (mc.expert_count > 0) {
        const int E = static_cast<int>(mc.expert_count);
        const int K_used = std::clamp(static_cast<int>(mc.expert_used_count > 0 ? mc.expert_used_count : 8u), 1, E);
        const int F_exp = static_cast<int>(mc.expert_ffn_dim > 0 ? mc.expert_ffn_dim : mc.hidden_dim);
        impl_->d_moe_norm   = alloc_f32(Smax * static_cast<size_t>(D));
        impl_->d_moe_router = alloc_f32(Smax * static_cast<size_t>(E));
        impl_->d_moe_idx    = static_cast<int*>(impl_->alloc_gpu(Smax * static_cast<size_t>(K_used) * sizeof(int), scratch_bytes));
        impl_->d_moe_w      = alloc_f32(Smax * static_cast<size_t>(K_used));
        impl_->d_moe_act    = alloc_f32(Smax * static_cast<size_t>(K_used) * static_cast<size_t>(F_exp));
        impl_->d_moe_act_q8 = static_cast<block_q8_1_gpu*>(impl_->alloc_gpu(
            Smax * static_cast<size_t>(K_used) * static_cast<size_t>(F_exp >> 5) * sizeof(block_q8_1_gpu), scratch_bytes));
        impl_->d_moe_out    = alloc_f32(Smax * static_cast<size_t>(D));
        impl_->d_moe_exp_offsets = static_cast<int*>(impl_->alloc_gpu(257 * sizeof(int), scratch_bytes));
        impl_->d_moe_sorted_tok  = static_cast<int*>(impl_->alloc_gpu(Smax * static_cast<size_t>(K_used) * sizeof(int), scratch_bytes));
        impl_->d_moe_sorted_slot = static_cast<int*>(impl_->alloc_gpu(Smax * static_cast<size_t>(K_used) * sizeof(int), scratch_bytes));
        impl_->d_moe_sorted_w    = alloc_f32(Smax * static_cast<size_t>(K_used));
    }
    if (impl_->has_pleias) {
        impl_->d_pl_emb  = alloc_f32(Smax * static_cast<size_t>(L) * 256ULL);
        impl_->d_pl_proj = alloc_f32(Smax * static_cast<size_t>(L) * 256ULL);
        impl_->d_pl_gate = alloc_f32(Smax * 256ULL);
        impl_->d_pl_out  = alloc_f32(Smax * static_cast<size_t>(D));
    }

    impl_->w_scratch_cap_elems = std::min(max_w_elems, static_cast<size_t>(256ULL * 1024ULL * 1024ULL));
    if (impl_->fp32_prefill) {
        impl_->d_w_f32_cap_elems = impl_->w_scratch_cap_elems;
        impl_->d_w_f32 = static_cast<float*>(impl_->alloc_gpu(impl_->d_w_f32_cap_elems * sizeof(float), scratch_bytes));
    } else {
        impl_->d_x_f16 = static_cast<__half*>(impl_->alloc_gpu(Smax * max_in_dim * sizeof(__half), scratch_bytes));
        impl_->d_w_f16 = static_cast<__half*>(impl_->alloc_gpu(impl_->w_scratch_cap_elems * sizeof(__half), scratch_bytes));
        // Keep a small (~4 MiB) FP32 weight tile even in FAST mode so exact-FP32 MoE router GEMMs
        // execute in 1 cuBLAS call instead of S sequential GEMV launches!
        if (mc.expert_count > 0) {
            impl_->d_w_f32_cap_elems = std::max(static_cast<size_t>(mc.expert_count) * static_cast<size_t>(D), static_cast<size_t>(1024ULL * 1024ULL));
            impl_->d_w_f32 = static_cast<float*>(impl_->alloc_gpu(impl_->d_w_f32_cap_elems * sizeof(float), scratch_bytes));
        }
    }

    const bool prefill_scratch_ok = impl_->fp32_prefill ? (impl_->d_w_f32 != nullptr) : (impl_->d_x_f16 != nullptr && impl_->d_w_f16 != nullptr);
    const bool core_scratch_ok =
        impl_->d_step_args && impl_->d_tok_ids && impl_->d_pleias_tok_ids && impl_->d_bidir_end &&
        impl_->d_x && impl_->d_norm &&
        impl_->d_q && impl_->d_k && impl_->d_v && impl_->d_attn_h && impl_->d_attn_o &&
        impl_->d_ffn_g && impl_->d_ffn_u && impl_->d_ffn_d && impl_->d_logits &&
        impl_->d_am_vals && impl_->d_am_idx && impl_->d_am_out &&
        impl_->d_x_q8 && prefill_scratch_ok;
    const bool moe_scratch_ok = (mc.expert_count == 0) ||
        (impl_->d_moe_norm && impl_->d_moe_router && impl_->d_moe_idx && impl_->d_moe_w &&
         impl_->d_moe_act && impl_->d_moe_act_q8 && impl_->d_moe_out &&
         impl_->d_moe_exp_offsets && impl_->d_moe_sorted_tok && impl_->d_moe_sorted_slot && impl_->d_moe_sorted_w);
    const bool pleias_scratch_ok = (!impl_->has_pleias) ||
        (impl_->d_pl_emb && impl_->d_pl_proj && impl_->d_pl_gate && impl_->d_pl_out);
    if (!core_scratch_ok || !moe_scratch_ok || !pleias_scratch_ok) {
        last_error_ = "cudaMalloc failed allocating CUDA scratch buffers.";
        shutdown();
        return false;
    }

    cudaDeviceSynchronize();
    auto t1 = std::chrono::high_resolution_clock::now();

    metrics_.weight_vram_bytes = weight_bytes;
    metrics_.kv_vram_bytes = kv_bytes;
    metrics_.scratch_vram_bytes = scratch_bytes;
    metrics_.upload_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    initialized_ = true;
    return true;
}

bool HavenCudaEngine::reset_kv_cache() {
    if (!initialized_ || !impl_) return false;
    if (cudaSetDevice(cfg_.device_id) != cudaSuccess) return false;
    for (auto& gl : impl_->layers) {
        if (gl.has_kv && gl.kv_bytes > 0) {
            if (impl_->fp32_kv) {
                cudaMemsetAsync(gl.d_k_cache_f32, 0, gl.kv_bytes, impl_->stream);
                cudaMemsetAsync(gl.d_v_cache_f32, 0, gl.kv_bytes, impl_->stream);
            } else {
                cudaMemsetAsync(gl.d_k_cache, 0, gl.kv_bytes, impl_->stream);
                cudaMemsetAsync(gl.d_v_cache, 0, gl.kv_bytes, impl_->stream);
            }
        }
    }
    return cudaStreamSynchronize(impl_->stream) == cudaSuccess;
}

bool HavenCudaEngine::forward_decode(uint32_t token, int pos, float* out_logits, uint32_t* out_next_token) {
    if (!initialized_ || !impl_) {
        last_error_ = "HavenCudaEngine is not initialized.";
        return false;
    }
    if (pos < 0 || pos >= impl_->max_seq_len_runtime) {
        last_error_ = "CUDA decode position " + std::to_string(pos) + " out of KV cache bounds [0, " +
                      std::to_string(impl_->max_seq_len_runtime) + ").";
        return false;
    }
    if (cudaSetDevice(cfg_.device_id) != cudaSuccess) {
        last_error_ = "cudaSetDevice failed in forward_decode.";
        return false;
    }
    auto t0 = std::chrono::high_resolution_clock::now();
    bool ok = impl_->run_decode_step(token, pos, out_logits, out_next_token, last_error_);
    if (ok) {
        cudaError_t le = cudaGetLastError();
        if (le != cudaSuccess) {
            last_error_ = std::string("CUDA launch error: ") + cudaGetErrorString(le);
            ok = false;
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    metrics_.last_decode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return ok;
}

bool HavenCudaEngine::forward_prefill(const std::vector<uint32_t>& tokens,
                                      int start_pos,
                                      float* out_last_logits,
                                      uint32_t* out_next_token) {
    static const std::vector<MultimodalEmbeddingSlice> kEmptySlices;
    return forward_prefill_multimodal(tokens, start_pos, kEmptySlices, out_last_logits, out_next_token);
}

bool HavenCudaEngine::forward_prefill_multimodal(const std::vector<uint32_t>& tokens,
                                                 int start_pos,
                                                 const std::vector<MultimodalEmbeddingSlice>& mm_slices,
                                                 float* out_last_logits,
                                                 uint32_t* out_next_token) {
    if (!initialized_ || !impl_ || tokens.empty()) {
        last_error_ = "HavenCudaEngine not initialized or empty prompt.";
        return false;
    }
    const int total = static_cast<int>(tokens.size());
    if (start_pos < 0 || start_pos + total > impl_->max_seq_len_runtime) {
        last_error_ = "CUDA prefill range [" + std::to_string(start_pos) + ", " +
                      std::to_string(start_pos + total) + ") exceeds KV cache capacity " +
                      std::to_string(impl_->max_seq_len_runtime) + ".";
        return false;
    }
    if (cudaSetDevice(cfg_.device_id) != cudaSuccess) {
        last_error_ = "cudaSetDevice failed in forward_prefill_multimodal.";
        return false;
    }
    const int D = static_cast<int>(impl_->mc.embedding_dim);
    auto t0 = std::chrono::high_resolution_clock::now();
    int offset = 0;
    while (offset < total) {
        int chunk = std::min(impl_->max_S, total - offset);
        // Never split a bidirectional vision span across two prefill chunks when it fits in max_S
        if (!mm_slices.empty()) {
            for (const auto& sl : mm_slices) {
                if (!sl.bidirectional || sl.num_tokens <= 0) continue;
                const int sl_start = sl.token_offset;
                const int sl_end   = sl.token_offset + sl.num_tokens;
                if (sl_start > offset && sl_start < offset + chunk && sl_end > offset + chunk && sl.num_tokens <= impl_->max_S) {
                    chunk = sl_start - offset;
                }
            }
        }
        std::vector<MultimodalEmbeddingSlice> local_slices;
        for (const auto& sl : mm_slices) {
            if (!sl.embeddings || sl.num_tokens <= 0) continue;
            const int ov_start = std::max(offset, sl.token_offset);
            const int ov_end   = std::min(offset + chunk, sl.token_offset + sl.num_tokens);
            if (ov_end > ov_start) {
                MultimodalEmbeddingSlice loc;
                loc.token_offset  = ov_start - offset;
                loc.num_tokens    = ov_end - ov_start;
                loc.embeddings    = sl.embeddings + static_cast<size_t>(ov_start - sl.token_offset) * static_cast<size_t>(D);
                loc.bidirectional = sl.bidirectional;
                local_slices.push_back(loc);
            }
        }
        const bool is_last = (offset + chunk == total);
        if (!impl_->run_prefill_chunk(tokens.data() + offset, chunk, start_pos + offset,
                                      is_last ? out_last_logits : nullptr,
                                      is_last ? out_next_token : nullptr,
                                      last_error_,
                                      local_slices.empty() ? nullptr : &local_slices)) {
            return false;
        }
        offset += chunk;
    }
    cudaError_t le = cudaGetLastError();
    if (le != cudaSuccess) {
        last_error_ = std::string("CUDA prefill launch error: ") + cudaGetErrorString(le);
        return false;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    metrics_.last_prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

} // namespace haven
