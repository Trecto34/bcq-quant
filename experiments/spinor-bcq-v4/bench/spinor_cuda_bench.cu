#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

__device__ __forceinline__ half2 unpack_h2(uint32_t u) {
    return *reinterpret_cast<const half2 *>(&u);
}
__device__ __forceinline__ half2 swap_h2(half2 h) {
    uint32_t u = *reinterpret_cast<const uint32_t *>(&h);
    u = (u >> 16) | (u << 16);
    return *reinterpret_cast<const half2 *>(&u);
}

__constant__ float c_sc3[8] = {0.0f, 0.48f, 0.66f, 0.73f, 0.80f, 0.87f, 0.935f, 1.00f};
__constant__ float2 c_cs16[16] = {
    { 1.000000f,  0.000000f}, { 0.980785f,  0.195090f},
    { 0.923880f,  0.382683f}, { 0.831470f,  0.555570f},
    { 0.707107f,  0.707107f}, { 0.555570f,  0.831470f},
    { 0.382683f,  0.923880f}, { 0.195090f,  0.980785f},
    { 0.000000f,  1.000000f}, {-0.195090f,  0.980785f},
    {-0.382683f,  0.923880f}, {-0.555570f,  0.831470f},
    {-0.707107f,  0.707107f}, {-0.831470f,  0.555570f},
    {-0.923880f,  0.382683f}, {-0.980785f,  0.195090f}
};
__constant__ float c_sc2[4] = {0.68f, 0.81f, 0.91f, 1.00f};
__constant__ float4 c_gl2[64];

template <int CODEC, int SPINOR, int LPR, int T>
__global__ void k_gemv_spinor(const uint4 * __restrict__ w4,
                              const uint32_t * __restrict__ hi,
                              const uint8_t * __restrict__ sc_u8,
                              const half * __restrict__ s_row,
                              const uint4 * __restrict__ x4,
                              const uint32_t * __restrict__ cb,
                              float * __restrict__ y,
                              uint32_t N, uint32_t K, uint32_t n_mat, uint32_t xshared) {
    const uint32_t lane = threadIdx.x & 31u;
    uint32_t cbreg = cb[lane & (CODEC == 3 ? 31u : 15u)];

    const uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row_g = g / LPR;
    const uint32_t j = g % LPR;
    if (row_g >= n_mat * N) return;
    const uint32_t m = row_g / N;
    const uint32_t r = row_g % N;
    const uint32_t nl = K / 64u;
    const uint32_t ng = K / 128u;
    const uint32_t base_w4 = (m * N + r) * nl;
    const uint32_t base_sc = (m * N + r) * ng;
    const uint32_t base_x4 = xshared ? 0u : (m * (K / 8u));
    const float sr = __half2float(s_row[m * N + r]);

    float acc = 0.0f;
    #pragma unroll
    for (uint32_t t = 0; t < T; t++) {
        uint32_t li = t * LPR + j;
        uint4 w = w4[base_w4 + li];
        uint32_t hv = (CODEC == 3) ? hi[base_w4 + li] : 0u;
        uint8_t u8 = sc_u8[base_sc + (li >> 1)];

        half2 a0 = __float2half2_rn(0.0f), a1 = a0, a2 = a0, a3 = a0;
        half2 b0 = a0, b1 = a0, b2 = a0, b3 = a0;

        #pragma unroll
        for (uint32_t q = 0; q < 4u; q++) {
            uint32_t wq = (q == 0) ? w.x : (q == 1 ? w.y : (q == 2 ? w.z : w.w));
            #pragma unroll
            for (uint32_t h = 0; h < 2u; h++) {
                uint4 xv = x4[base_x4 + (t * 8u + q * 2u + h) * LPR + j];
                uint32_t p0 = h * 4u;
                uint32_t i0 = (wq >> (4u * (p0 + 0u))) & 15u;
                uint32_t i1 = (wq >> (4u * (p0 + 1u))) & 15u;
                uint32_t i2 = (wq >> (4u * (p0 + 2u))) & 15u;
                uint32_t i3 = (wq >> (4u * (p0 + 3u))) & 15u;
                if (CODEC == 3) {
                    i0 |= ((hv >> (q * 8u + p0 + 0u)) & 1u) << 4u;
                    i1 |= ((hv >> (q * 8u + p0 + 1u)) & 1u) << 4u;
                    i2 |= ((hv >> (q * 8u + p0 + 2u)) & 1u) << 4u;
                    i3 |= ((hv >> (q * 8u + p0 + 3u)) & 1u) << 4u;
                }
                half2 v0 = unpack_h2(__shfl_sync(0xffffffffu, cbreg, i0));
                half2 v1 = unpack_h2(__shfl_sync(0xffffffffu, cbreg, i1));
                half2 v2 = unpack_h2(__shfl_sync(0xffffffffu, cbreg, i2));
                half2 v3 = unpack_h2(__shfl_sync(0xffffffffu, cbreg, i3));
                half2 x0 = unpack_h2(xv.x), x1 = unpack_h2(xv.y), x2 = unpack_h2(xv.z), x3 = unpack_h2(xv.w);
                a0 = __hfma2(v0, x0, a0);
                a1 = __hfma2(v1, x1, a1);
                a2 = __hfma2(v2, x2, a2);
                a3 = __hfma2(v3, x3, a3);
                if (SPINOR > 0) {
                    b0 = __hfma2(v0, swap_h2(x0), b0);
                    b1 = __hfma2(v1, swap_h2(x1), b1);
                    b2 = __hfma2(v2, swap_h2(x2), b2);
                    b3 = __hfma2(v3, swap_h2(x3), b3);
                }
            }
        }
        half2 sa = __hadd2(__hadd2(a0, a1), __hadd2(a2, a3));
        float ax = __low2float(sa), ay = __high2float(sa);
        if (SPINOR == 0) {
            acc += (float(u8) * sr) * (ax + ay);
        } else if (SPINOR == 1) {
            half2 sb = __hadd2(__hadd2(b0, b1), __hadd2(b2, b3));
            float bx = __low2float(sb), by = __high2float(sb);
            float sc = c_sc3[u8 & 7u] * sr;
            float2 cs = c_cs16[(u8 >> 3u) & 15u];
            bool refl = (u8 & 128u) != 0u;
            float d0 = refl ? (ax - ay) : (ax + ay);
            float d1 = refl ? (bx + by) : (bx - by);
            acc += sc * (cs.x * d0 + cs.y * d1);
        } else {
            half2 sb = __hadd2(__hadd2(b0, b1), __hadd2(b2, b3));
            float bx = __low2float(sb), by = __high2float(sb);
            float sc = c_sc2[u8 & 3u] * sr;
            float4 m4 = c_gl2[u8 >> 2u];
            acc += sc * (m4.x * ax + m4.y * ay + m4.z * by + m4.w * bx);
        }
    }
    #pragma unroll
    for (uint32_t o = LPR / 2u; o > 0u; o >>= 1u) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (j == 0u) y[row_g] = acc;
}

template <int CODEC, int SPINOR, int LPR, int T>
static double bench_one(const char *label, uint32_t N, uint32_t K, uint32_t n_mat, uint32_t xshared,
                        const uint4 *w4, const uint32_t *hi, const uint8_t *sc_u8, const half *s_row,
                        const uint4 *x4, const uint32_t *cb, float *y) {
    uint32_t total_threads = n_mat * N * LPR;
    uint32_t blocks = (total_threads + 255u) / 256u;
    const uint32_t slots = 16; // rotate base across 16 copies (~256+ MB) to defeat L2
    uint32_t nl = K / 64u, ng = K / 128u;
    size_t mat_w4 = (size_t)n_mat * N * nl;
    size_t mat_sc = (size_t)n_mat * N * ng;
    size_t mat_sr = (size_t)n_mat * N;

    for (int w = 0; w < 16; w++) {
        uint32_t s = w % slots;
        k_gemv_spinor<CODEC, SPINOR, LPR, T><<<blocks, 256>>>(
            w4 + s * mat_w4, hi + s * mat_w4, sc_u8 + s * mat_sc, s_row + s * mat_sr, x4, cb, y, N, K, n_mat, xshared);
    }
    cudaDeviceSynchronize();

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    const int REPS = 128;
    cudaEventRecord(ev0);
    for (int r = 0; r < REPS; r++) {
        uint32_t s = r % slots;
        k_gemv_spinor<CODEC, SPINOR, LPR, T><<<blocks, 256>>>(
            w4 + s * mat_w4, hi + s * mat_w4, sc_u8 + s * mat_sc, s_row + s * mat_sr, x4, cb, y, N, K, n_mat, xshared);
    }
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);

    double us = (ms * 1000.0) / REPS;
    double bytes = (double)n_mat * N * (nl * 16.0 + (CODEC == 3 ? nl * 4.0 : 0.0) + ng * 1.0 + 2.0);
    double gbs = bytes / (us * 1e3);
    printf("%-18s | %.1f us | %.1f GB/s | %.1f Gw/s\n", label, us, gbs, (double)n_mat * N * K / (us * 1e3));
    return gbs;
}

int main() {
    float4 h_gl2[64];
    for (int i = 0; i < 64; i++) h_gl2[i] = make_float4(1.0f, 1.0f, 0.1f, -0.1f);
    cudaMemcpyToSymbol(c_gl2, h_gl2, sizeof(h_gl2));

    // Allocate enough for 16 slots of gate_up (8 * 1024 * 2048)
    size_t max_w4 = 16ull * 8 * 1024 * (2048 / 64);
    size_t max_sc = 16ull * 8 * 1024 * (2048 / 128);
    size_t max_sr = 16ull * 8 * 1024;
    uint4 *w4, *x4; uint32_t *hi, *cb; uint8_t *sc_u8; half *s_row; float *y;
    cudaMalloc(&w4, max_w4 * sizeof(uint4));
    cudaMalloc(&hi, max_w4 * sizeof(uint32_t));
    cudaMalloc(&sc_u8, max_sc);
    cudaMalloc(&s_row, max_sr * sizeof(half));
    cudaMalloc(&x4, 8 * (2048 / 8) * sizeof(uint4));
    cudaMalloc(&cb, 32 * sizeof(uint32_t));
    cudaMalloc(&y, 8 * 2048 * sizeof(float));
    cudaMemset(w4, 0x5a, max_w4 * sizeof(uint4));
    cudaMemset(hi, 0x33, max_w4 * sizeof(uint32_t));
    cudaMemset(sc_u8, 0x77, max_sc);
    cudaMemset(s_row, 0x3c, max_sr * sizeof(half));
    cudaMemset(x4, 0x3c, 8 * (2048 / 8) * sizeof(uint4));
    cudaMemset(cb, 0x3c, 32 * sizeof(uint32_t));

    printf("=== gate_up (8 experts x 1024 x 2048, LPR=16, T=2) ===\n");
    double g0 = bench_one<2, 0, 16, 2>("pv2  SPINOR=0 base", 1024, 2048, 8, 1, w4, hi, sc_u8, s_row, x4, cb, y);
    double g1 = bench_one<2, 1, 16, 2>("pv2  3s_O2_32",      1024, 2048, 8, 1, w4, hi, sc_u8, s_row, x4, cb, y);
    double g2 = bench_one<2, 2, 16, 2>("pv2  2s_GL2_64",    1024, 2048, 8, 1, w4, hi, sc_u8, s_row, x4, cb, y);
    printf("  ratio vs base: 3s_O2_32=%.1f%%, 2s_GL2_64=%.1f%%\n", 100.0 * g1 / g0, 100.0 * g2 / g0);

    g0 = bench_one<3, 0, 16, 2>("pv25 SPINOR=0 base", 1024, 2048, 8, 1, w4, hi, sc_u8, s_row, x4, cb, y);
    g1 = bench_one<3, 1, 16, 2>("pv25 3s_O2_32",      1024, 2048, 8, 1, w4, hi, sc_u8, s_row, x4, cb, y);
    g2 = bench_one<3, 2, 16, 2>("pv25 2s_GL2_64",    1024, 2048, 8, 1, w4, hi, sc_u8, s_row, x4, cb, y);
    printf("  ratio vs base: 3s_O2_32=%.1f%%, 2s_GL2_64=%.1f%%\n", 100.0 * g1 / g0, 100.0 * g2 / g0);

    printf("\n=== down (8 experts x 2048 x 512, LPR=4, T=2) ===\n");
    g0 = bench_one<2, 0, 4, 2>("pv2  SPINOR=0 base", 2048, 512, 8, 0, w4, hi, sc_u8, s_row, x4, cb, y);
    g1 = bench_one<2, 1, 4, 2>("pv2  3s_O2_32",      2048, 512, 8, 0, w4, hi, sc_u8, s_row, x4, cb, y);
    g2 = bench_one<2, 2, 4, 2>("pv2  2s_GL2_64",    2048, 512, 8, 0, w4, hi, sc_u8, s_row, x4, cb, y);
    printf("  ratio vs base: 3s_O2_32=%.1f%%, 2s_GL2_64=%.1f%%\n", 100.0 * g1 / g0, 100.0 * g2 / g0);

    g0 = bench_one<3, 0, 4, 2>("pv25 SPINOR=0 base", 2048, 512, 8, 0, w4, hi, sc_u8, s_row, x4, cb, y);
    g1 = bench_one<3, 1, 4, 2>("pv25 3s_O2_32",      2048, 512, 8, 0, w4, hi, sc_u8, s_row, x4, cb, y);
    g2 = bench_one<3, 2, 4, 2>("pv25 2s_GL2_64",    2048, 512, 8, 0, w4, hi, sc_u8, s_row, x4, cb, y);
    printf("  ratio vs base: 3s_O2_32=%.1f%%, 2s_GL2_64=%.1f%%\n", 100.0 * g1 / g0, 100.0 * g2 / g0);
    return 0;
}
