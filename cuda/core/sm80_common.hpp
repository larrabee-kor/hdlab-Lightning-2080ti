// Modified for the RTX 2080 Ti (sm_75) port.
#pragma once

#include <climits>
#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define HDLAB_HD __host__ __device__ __forceinline__
#else
#define HDLAB_HD inline
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
#error "FITQ10 kernels require NVIDIA Turing (sm_75) or newer"
#endif

namespace hdlab {

enum class ExecMode : uint32_t { Strict, Fast };

inline constexpr unsigned sm_arch = 80;
// A hint only: sm_80 maps 75% of 192 KiB to 132 KiB SMEM; sm_75 has 64 KiB
// SMEM / 32 KiB L1 and the driver picks the nearest valid capacity (64 KiB).
inline constexpr int sm80_carveout_percent = 75;
inline constexpr unsigned warp_width = 32;
inline constexpr unsigned max_cta_threads = 1024;
inline constexpr unsigned page_tokens = 64;

// The host test build measures the compiled core objects before building tests.
#ifdef HDLAB_CORE_BSS_BYTES
static_assert(HDLAB_CORE_BSS_BYTES == 0, "Core scratch must use arena workspace, never .bss");
#endif

HDLAB_HD constexpr uint32_t smem_stride_u32(uint32_t w) {
    return w + ((w % 8u == 0u) ? 4u : 0u);
}
HDLAB_HD constexpr unsigned lane_id(unsigned thread) { return thread % warp_width; }
HDLAB_HD constexpr unsigned warp_id(unsigned thread) { return thread / warp_width; }
HDLAB_HD constexpr bool valid_cta(unsigned threads) {
    return threads && threads <= max_cta_threads && lane_id(threads) == 0;
}
// Hopper (sm_90) and Blackwell (sm_100/103/120/121) ptxas in CUDA 13 needs a few
// extra registers on tight SM80 launch bounds. Relax min-CTA bounds only on sm_90+
// so sm_80/86/87/89 machine code stays untouched while eliminating sm_90+ spills.
HDLAB_HD constexpr unsigned sm90_relax_blocks(unsigned blocks, [[maybe_unused]] unsigned delta = 1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return blocks > delta ? blocks - delta : 1u;
#else
    return blocks;
#endif
}
// Turing has 32 warps, 16 CTAs and 1024 threads per SM, so a min-CTA target
// above 1024/threads has no valid value: ptxas ignores it with a warning.
HDLAB_HD constexpr unsigned sm75_cap_min_blocks(unsigned blocks, unsigned cap) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    return blocks > cap ? cap : blocks;
#else
    (void)cap;
    return blocks;
#endif
}
#ifdef __CUDACC__
// Configure once at initialization. Only larger kernels need the dynamic SMEM opt-in.
inline cudaError_t configure_sm80_kernel_attrs(const void* fn, std::size_t dynamic_smem_bytes) {
    if (!fn || dynamic_smem_bytes > INT_MAX) return cudaErrorInvalidValue;
    const auto status = cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                             sm80_carveout_percent);
    if (status != cudaSuccess || dynamic_smem_bytes <= 48u * 1024u) return status;
    return cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                static_cast<int>(dynamic_smem_bytes));
}

__device__ __forceinline__ unsigned cta_thread() {
    return threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
}

// sm_75 equivalents of the sm_80 instructions used below. Values are the
// exact same calculation; only the instruction sequence differs.
namespace sm75 {
__device__ __forceinline__ int reduce_add(int v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_add_sync(0xffffffffu, v);
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
#endif
}

__device__ __forceinline__ unsigned reduce_add(unsigned v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_add_sync(0xffffffffu, v);
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
#endif
}

__device__ __forceinline__ unsigned reduce_max(unsigned v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_max_sync(0xffffffffu, v);
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const unsigned other = __shfl_xor_sync(0xffffffffu, v, off);
        v = v > other ? v : other;
    }
    return v;
#endif
}

__device__ __forceinline__ int reduce_max(int v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_max_sync(0xffffffffu, v);
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const int other = __shfl_xor_sync(0xffffffffu, v, off);
        v = v > other ? v : other;
    }
    return v;
#endif
}

__device__ __forceinline__ unsigned reduce_min(unsigned v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_min_sync(0xffffffffu, v);
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const unsigned other = __shfl_xor_sync(0xffffffffu, v, off);
        v = v < other ? v : other;
    }
    return v;
#endif
}

// Group-scoped maximum: XOR offsets only when the partner lane is inside the
// caller's mask, so groups of 8/16 lanes never mix with neighbouring groups.
__device__ __forceinline__ unsigned reduce_max_masked(unsigned mask, unsigned v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_max_sync(mask, v);
#else
    const unsigned lane = threadIdx.x & 31u;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        if ((mask >> (lane ^ unsigned(off))) & 1u) {
            const unsigned other = __shfl_xor_sync(mask, v, off);
            v = v > other ? v : other;
        }
    }
    return v;
#endif
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(uint32_t(__cvta_generic_to_shared(dst))), "l"(src) : "memory");
#else
    *reinterpret_cast<uint4*>(dst) = __ldg(reinterpret_cast<const uint4*>(src));
#endif
}

__device__ __forceinline__ void cp_async16_zfill(void* dst, const void* src, int src_size) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(uint32_t(__cvta_generic_to_shared(dst))), "l"(src), "r"(src_size) : "memory");
#else
    uint4 v = make_uint4(0, 0, 0, 0);
    if (src_size >= 16) v = __ldg(reinterpret_cast<const uint4*>(src));
    else if (src_size >= 8) {
        const uint2 h = __ldg(reinterpret_cast<const uint2*>(src));
        v.x = h.x; v.y = h.y;
    } else if (src_size > 0) {
        v.x = __ldg(reinterpret_cast<const uint32_t*>(src));
    }
    *reinterpret_cast<uint4*>(dst) = v;
#endif
}

__device__ __forceinline__ void cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
#else
    auto one = [](float x) -> uint32_t {
        const uint32_t u = __float_as_uint(x);
        if ((u & 0x7fffffffu) > 0x7f800000u) return (u >> 16) | 64u;
        return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    };
    return one(lo) | (one(hi) << 16);
#endif
}

__device__ __forceinline__ uint64_t l2_evict_first() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
#else
    return 0;
#endif
}

__device__ __forceinline__ void mma_u8s8_m8n8k16(int& c0, int& c1, uint32_t a, uint32_t b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
}

__device__ __forceinline__ void mma_s8s8_m8n8k16(int& c0, int& c1, uint32_t a, uint32_t b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
}

__device__ __forceinline__ void mma_u4u4_m8n8k32(int& c0, int& c1, uint32_t a, uint32_t b) {
    asm volatile("mma.sync.aligned.m8n8k32.row.col.s32.u4.u4.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
}

__device__ __forceinline__ void mma_u8s8_m16n8k32(int& d0, int& d1, int& d2, int& d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    mma_u8s8_m8n8k16(d0, d1, a0, b0);
    mma_u8s8_m8n8k16(d2, d3, a1, b0);
    mma_u8s8_m8n8k16(d0, d1, a2, b1);
    mma_u8s8_m8n8k16(d2, d3, a3, b1);
#endif
}

__device__ __forceinline__ void mma_s8s8_m16n8k32(int& d0, int& d1, int& d2, int& d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    mma_s8s8_m8n8k16(d0, d1, a0, b0);
    mma_s8s8_m8n8k16(d2, d3, a1, b0);
    mma_s8s8_m8n8k16(d0, d1, a2, b1);
    mma_s8s8_m8n8k16(d2, d3, a3, b1);
#endif
}

__device__ __forceinline__ void mma_u4u4_m16n8k64(int& d0, int& d1, int& d2, int& d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.u4.u4.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    mma_u4u4_m8n8k32(d0, d1, a0, b0);
    mma_u4u4_m8n8k32(d2, d3, a1, b0);
    mma_u4u4_m8n8k32(d0, d1, a2, b1);
    mma_u4u4_m8n8k32(d2, d3, a3, b1);
#endif
}

// mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 on sm_80+; on sm_75
// the same D = A*B + C is computed from the fragment lanes in FP32 by a
// single out-of-line helper (inlining it per call site made PTX huge).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
__device__ __noinline__ void mma_bf16_m16n8k16_f32_emul(
        float* out,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1,
        float c0, float c1, float c2, float c3) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned g = lane >> 2, t = lane & 3u;
    const uint32_t ar[4] = {a0, a1, a2, a3};
    const uint32_t br[2] = {b0, b1};
    float acc[4] = {c0, c1, c2, c3};
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        const unsigned row_side = j >> 1;
        const unsigned n = 2u * t + (j & 1u);
#pragma unroll
        for (unsigned k = 0; k < 16; ++k) {
            const uint32_t av = __shfl_sync(0xffffffffu, ar[((k >> 3) << 1) + row_side],
                                            4u * g + ((k & 7u) >> 1));
            const uint32_t bv = __shfl_sync(0xffffffffu, br[k >> 3],
                                            4u * n + ((k & 7u) >> 1));
            const float af = __uint_as_float(((k & 1u) ? (av >> 16) : (av & 0xffffu)) << 16);
            const float bf = __uint_as_float(((k & 1u) ? (bv >> 16) : (bv & 0xffffu)) << 16);
            acc[j] = __fmaf_rn(af, bf, acc[j]);
        }
    }
    out[0] = acc[0]; out[1] = acc[1]; out[2] = acc[2]; out[3] = acc[3];
}
#endif

__device__ __forceinline__ void mma_bf16_m16n8k16_f32(
        float& d0, float& d1, float& d2, float& d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1,
        float c0, float c1, float c2, float c3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#elif defined(__CUDA_ARCH__)
    float r[4];
    mma_bf16_m16n8k16_f32_emul(r, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
    d0 = r[0]; d1 = r[1]; d2 = r[2]; d3 = r[3];
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    (void)c0; (void)c1; (void)c2; (void)c3;
#endif
}

} // namespace sm75
#endif

HDLAB_HD constexpr bool power_of_two(uint64_t x) { return x && !(x & (x - 1)); }
HDLAB_HD constexpr bool checked_add(uint64_t a, uint64_t b, uint64_t& out) {
    if (b > UINT64_MAX - a) return false;
    out = a + b;
    return true;
}
HDLAB_HD constexpr bool checked_mul(uint64_t a, uint64_t b, uint64_t& out) {
    if (a && b > UINT64_MAX / a) return false;
    out = a * b;
    return true;
}
HDLAB_HD constexpr bool align_up(uint64_t bytes, uint64_t alignment, uint64_t& out) {
    uint64_t sum = 0;
    if (!power_of_two(alignment) || !checked_add(bytes, alignment - 1, sum)) return false;
    out = sum & ~(alignment - 1);
    return true;
}
HDLAB_HD constexpr uint64_t ceil_div(uint64_t x, uint64_t divisor) {
    return x / divisor + (x % divisor != 0);
}
HDLAB_HD constexpr bool fits(uint64_t start, uint64_t size, uint64_t capacity) {
    return start <= capacity && size <= capacity - start;
}

} // namespace hdlab
