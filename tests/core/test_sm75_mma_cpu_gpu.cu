// Added for the RTX 2080 Ti (sm_75) port.
#include "core/sm80_common.hpp"
#include "check.hpp"

#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {

__global__ void probe_u8s8_k32(int4* out, const uint4* fa, const uint2* fb, const int4* fc, int* arch) {
    const int l = threadIdx.x;
    int4 c = fc[l]; const uint4 a = fa[l]; const uint2 b = fb[l];
    hdlab::sm75::mma_u8s8_m16n8k32(c.x, c.y, c.z, c.w, a.x, a.y, a.z, a.w, b.x, b.y);
    out[l] = c;
#if defined(__CUDA_ARCH__)
    if (l == 0) *arch = (__CUDA_ARCH__ >= 800) ? 1 : 0;
#else
    if (l == 0) *arch = -1;
#endif
}

__global__ void probe_s8s8_k32(int4* out, const uint4* fa, const uint2* fb, const int4* fc, int* arch) {
    const int l = threadIdx.x;
    int4 c = fc[l]; const uint4 a = fa[l]; const uint2 b = fb[l];
    hdlab::sm75::mma_s8s8_m16n8k32(c.x, c.y, c.z, c.w, a.x, a.y, a.z, a.w, b.x, b.y);
    out[l] = c;
#if defined(__CUDA_ARCH__)
    if (l == 0) *arch = (__CUDA_ARCH__ >= 800) ? 1 : 0;
#else
    if (l == 0) *arch = -1;
#endif
}

__global__ void probe_u4_k64(int4* out, const uint4* fa, const uint2* fb, const int4* fc, int* arch) {
    const int l = threadIdx.x;
    int4 c = fc[l]; const uint4 a = fa[l]; const uint2 b = fb[l];
    hdlab::sm75::mma_u4u4_m16n8k64(c.x, c.y, c.z, c.w, a.x, a.y, a.z, a.w, b.x, b.y);
    out[l] = c;
#if defined(__CUDA_ARCH__)
    if (l == 0) *arch = (__CUDA_ARCH__ >= 800) ? 1 : 0;
#else
    if (l == 0) *arch = -1;
#endif
}

__global__ void probe_u8s8_k16(int2* out, const uint32_t* fa, const uint32_t* fb, const int2* fc, int* arch) {
    const int l = threadIdx.x;
    int2 c = fc[l];
    hdlab::sm75::mma_u8s8_m8n8k16(c.x, c.y, fa[l], fb[l]);
    out[l] = c;
#if defined(__CUDA_ARCH__)
    if (l == 0) *arch = (__CUDA_ARCH__ >= 800) ? 1 : 0;
#else
    if (l == 0) *arch = -1;
#endif
}

__global__ void probe_u4_k32(int2* out, const uint32_t* fa, const uint32_t* fb, const int2* fc, int* arch) {
    const int l = threadIdx.x;
    int2 c = fc[l];
    hdlab::sm75::mma_u4u4_m8n8k32(c.x, c.y, fa[l], fb[l]);
    out[l] = c;
#if defined(__CUDA_ARCH__)
    if (l == 0) *arch = (__CUDA_ARCH__ >= 800) ? 1 : 0;
#else
    if (l == 0) *arch = -1;
#endif
}

uint32_t pack(const int* v, int n, int width) {
    uint32_t r = 0;
    for (int i = 0; i < n; ++i) r |= (uint32_t)(v[i] & ((1 << width) - 1)) << (width * i);
    return r;
}

} // namespace

int main() {
    int devices = 0;
    const cudaError_t dev_err = cudaGetDeviceCount(&devices);
    if (dev_err == cudaErrorNoDevice || dev_err == cudaErrorInsufficientDriver ||
        (dev_err == cudaSuccess && devices == 0)) {
        std::printf("no CUDA device; skipping\n");
        return 77;
    }
    CHECK(dev_err == cudaSuccess);
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, 0) == cudaSuccess);
    std::printf("device=%s cc=%d.%d\n", prop.name, prop.major, prop.minor);

    std::mt19937 rng(20261226u);

    auto ints = [&](int lo, int hi, int n) {
        std::vector<int> v(n);
        std::uniform_int_distribution<int> d(lo, hi);
        for (int i = 0; i < n; ++i) { v[i] = d(rng); if (v[i] == 0) v[i] = lo < 0 ? -1 : 1; }
        return v;
    };

    int arch_host = -1;
    int* d_arch = nullptr;
    CHECK(cudaMalloc(&d_arch, sizeof(int)) == cudaSuccess);

    auto make_i4 = [&](const std::vector<int>& v) {
        std::vector<int4> h(32);
        for (int l = 0; l < 32; ++l) h[l] = make_int4(v[l * 4], v[l * 4 + 1], v[l * 4 + 2], v[l * 4 + 3]);
        return h;
    };

    // 16x8 output, K=32 (u8 x s8 and s8 x s8) and K=64 (u4 x u4).
    auto run_m16 = [&](const char* name, int K, int width, int alo, int ahi, int blo, int bhi, int op) {
        const int m = 16, n = 8;
        std::vector<int> A = ints(alo, ahi, m * K), B = ints(blo, bhi, K * n), C = ints(-500, 500, m * n);
        std::vector<int64_t> ref(m * n, 0);
        for (int r = 0; r < m; ++r)
            for (int c = 0; c < n; ++c) {
                int64_t s = C[r * n + c];
                for (int k = 0; k < K; ++k) s += int64_t(A[r * K + k]) * int64_t(B[k * n + c]);
                ref[r * n + c] = s;
            }
        std::vector<uint4> fa(32);
        std::vector<uint2> fb(32);
        std::vector<int4> fc(32);
        int64_t max_abs = 0;
        for (int l = 0; l < 32; ++l) {
            const int g = l >> 2, t = l & 3;
            const int step = width == 4 ? 8 : 4;
            const int half = K / 2;
            int a0[8], a1[8], a2[8], a3[8], b0[8], b1[8];
            for (int i = 0; i < step; ++i) {
                a0[i] = A[g * K + t * step + i];
                a1[i] = A[(g + 8) * K + t * step + i];
                a2[i] = A[g * K + half + t * step + i];
                a3[i] = A[(g + 8) * K + half + t * step + i];
                b0[i] = B[(t * step + i) * n + g];
                b1[i] = B[(half + t * step + i) * n + g];
            }
            fa[l] = make_uint4(pack(a0, step, width), pack(a1, step, width), pack(a2, step, width), pack(a3, step, width));
            fb[l] = make_uint2(pack(b0, step, width), pack(b1, step, width));
            fc[l] = make_int4(C[g * n + 2 * t], C[g * n + 2 * t + 1],
                              C[(g + 8) * n + 2 * t], C[(g + 8) * n + 2 * t + 1]);
        }
        for (auto x : ref) if (x > max_abs || -x > max_abs) max_abs = x > 0 ? x : -x;
        uint4* da = nullptr; uint2* db = nullptr; int4* dc = nullptr; int4* dout = nullptr;
        CHECK(cudaMalloc(&da, fa.size() * sizeof(uint4)) == cudaSuccess);
        CHECK(cudaMalloc(&db, fb.size() * sizeof(uint2)) == cudaSuccess);
        CHECK(cudaMalloc(&dc, fc.size() * sizeof(int4)) == cudaSuccess);
        CHECK(cudaMalloc(&dout, 32 * sizeof(int4)) == cudaSuccess);
        CHECK(cudaMemcpy(da, fa.data(), fa.size() * sizeof(uint4), cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(db, fb.data(), fb.size() * sizeof(uint2), cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(dc, fc.data(), fc.size() * sizeof(int4), cudaMemcpyHostToDevice) == cudaSuccess);
        // Subtract C on the CPU reference side so the device result D = A*B + C must equal ref.
        if (op == 0) probe_u8s8_k32<<<1, 32>>>((int4*)dout, (const uint4*)da, (const uint2*)db, (const int4*)dc, d_arch);
        if (op == 1) probe_s8s8_k32<<<1, 32>>>((int4*)dout, (const uint4*)da, (const uint2*)db, (const int4*)dc, d_arch);
        if (op == 2) probe_u4_k64<<<1, 32>>>((int4*)dout, (const uint4*)da, (const uint2*)db, (const int4*)dc, d_arch);
        CHECK(cudaGetLastError() == cudaSuccess);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        std::vector<int4> got(32);
        CHECK(cudaMemcpy(got.data(), dout, 32 * sizeof(int4), cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(cudaMemcpy(&arch_host, d_arch, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess);
        const bool fits = max_abs < 2000000000ll;
        CHECK(fits);
        uint32_t bad = 0, nonzero_c = 0;
        for (int l = 0; l < 32; ++l) {
            const int g = l >> 2, t = l & 3;
            const int exp[4] = {(int)ref[g * n + 2 * t], (int)ref[g * n + 2 * t + 1],
                                (int)ref[(g + 8) * n + 2 * t], (int)ref[(g + 8) * n + 2 * t + 1]};
            const int gotv[4] = {got[l].x, got[l].y, got[l].z, got[l].w};
            for (int i = 0; i < 4; ++i) {
                bad += (gotv[i] != exp[i]);
                nonzero_c += (exp[i] != C[((i < 2 ? g : g + 8) * n) + 2 * t + (i & 1)]);
            }
        }
        std::printf("%s: checks=128 mismatches=%u nonzero_C_effect=%u max_abs=%lld\n",
                    name, bad, nonzero_c, (long long)max_abs);
        CHECK(bad == 0);
        CHECK(nonzero_c > 0);
        CHECK(cudaFree(da) == cudaSuccess);
        CHECK(cudaFree(db) == cudaSuccess);
        CHECK(cudaFree(dc) == cudaSuccess);
        CHECK(cudaFree(dout) == cudaSuccess);
    };

    run_m16("mma_u8s8_m16n8k32", 32, 8, 1, 255, -128, 127, 0);
    run_m16("mma_s8s8_m16n8k32", 32, 8, -128, 127, -128, 127, 1);
    run_m16("mma_u4u4_m16n8k64", 64, 4, 1, 15, 1, 15, 2);

    auto run_m8 = [&](const char* name, int K, int width, int alo, int ahi, int blo, int bhi, int op) {
        const int m = 8, n = 8;
        std::vector<int> A = ints(alo, ahi, m * K), B = ints(blo, bhi, K * n), C = ints(-500, 500, m * n);
        std::vector<int64_t> ref(m * n, 0);
        for (int r = 0; r < m; ++r)
            for (int c = 0; c < n; ++c) {
                int64_t s = C[r * n + c];
                for (int k = 0; k < K; ++k) s += int64_t(A[r * K + k]) * int64_t(B[k * n + c]);
                ref[r * n + c] = s;
            }
        std::vector<uint32_t> fa(32), fb(32);
        std::vector<int2> fc(32);
        for (int l = 0; l < 32; ++l) {
            const int g = l >> 2, t = l & 3;
            const int step = width == 4 ? 8 : 4;
            int a0[8], b0[8];
            for (int i = 0; i < step; ++i) {
                a0[i] = A[g * K + t * step + i];
                b0[i] = B[(t * step + i) * n + g];
            }
            fa[l] = pack(a0, step, width);
            fb[l] = pack(b0, step, width);
            fc[l] = make_int2(C[g * n + 2 * t], C[g * n + 2 * t + 1]);
        }
        uint32_t* da = nullptr; uint32_t* db = nullptr; int2* dc = nullptr; int2* dout = nullptr;
        CHECK(cudaMalloc(&da, 32 * sizeof(uint32_t)) == cudaSuccess);
        CHECK(cudaMalloc(&db, 32 * sizeof(uint32_t)) == cudaSuccess);
        CHECK(cudaMalloc(&dc, 32 * sizeof(int2)) == cudaSuccess);
        CHECK(cudaMalloc(&dout, 32 * sizeof(int2)) == cudaSuccess);
        CHECK(cudaMemcpy(da, fa.data(), 32 * sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(db, fb.data(), 32 * sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(dc, fc.data(), 32 * sizeof(int2), cudaMemcpyHostToDevice) == cudaSuccess);
        if (op == 0) probe_u8s8_k16<<<1, 32>>>(dout, da, db, dc, d_arch);
        if (op == 1) probe_u4_k32<<<1, 32>>>(dout, da, db, dc, d_arch);
        CHECK(cudaGetLastError() == cudaSuccess);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        std::vector<int2> got(32);
        CHECK(cudaMemcpy(got.data(), dout, 32 * sizeof(int2), cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(cudaMemcpy(&arch_host, d_arch, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess);
        uint32_t bad = 0, nonzero_c = 0;
        for (int l = 0; l < 32; ++l) {
            const int g = l >> 2, t = l & 3;
            const int exp0 = (int)ref[g * n + 2 * t], exp1 = (int)ref[g * n + 2 * t + 1];
            bad += (got[l].x != exp0) + (got[l].y != exp1);
            nonzero_c += (exp0 != C[g * n + 2 * t]) + (exp1 != C[g * n + 2 * t + 1]);
        }
        std::printf("%s: checks=64 mismatches=%u nonzero_C_effect=%u\n", name, bad, nonzero_c);
        CHECK(bad == 0);
        CHECK(nonzero_c > 0);
        CHECK(cudaFree(da) == cudaSuccess);
        CHECK(cudaFree(db) == cudaSuccess);
        CHECK(cudaFree(dc) == cudaSuccess);
        CHECK(cudaFree(dout) == cudaSuccess);
    };

    run_m8("mma_u8s8_m8n8k16", 16, 8, 1, 255, -128, 127, 0);
    run_m8("mma_u4u4_m8n8k32", 32, 4, 1, 15, 1, 15, 1);

    CHECK(cudaFree(d_arch) == cudaSuccess);
    std::printf("sm75_branch_device_flag=%d (0 means the <800 split path ran)\n", arch_host);
    CHECK(arch_host == 0);
    std::printf("SM75 MMA helper CPU reference test passed\n");
    return 0;
}
