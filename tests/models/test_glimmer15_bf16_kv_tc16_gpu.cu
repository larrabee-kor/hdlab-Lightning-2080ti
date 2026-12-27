// Added for the RTX 2080 Ti (sm_75) port.
#include "models/muse_glimmer15/glimmer15_kernels.cuh"
#include "../core/check.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace hdlab::glimmer15;
using BF = __nv_bfloat16;

namespace {

constexpr uint32_t kRows = 16u;
constexpr uint32_t kQHeads = 16u;
constexpr uint32_t kKvHeads = 1u;
constexpr uint32_t kDim = 128u;
constexpr uint64_t kLayerStride = 64ull * kKvHeads * kDim;
constexpr uint64_t kPageStride = 2ull * kLayerStride;
constexpr float kAttnScale = 0.08838834764831843f; // 1/sqrt(128)

std::vector<float> run_case(uint32_t pos, float k0, float k1, float v0, float v1, bool simt, float out_init = 0.f) {
    const size_t qn = size_t(kRows) * kQHeads * kDim;
    std::vector<BF> q(qn, __float2bfloat16_rn(1.0f));
    std::vector<BF> gate(qn, __float2bfloat16_rn(0.0f));
    std::vector<BF> kv(size_t(kPageStride), __float2bfloat16_rn(0.0f));
    for (uint32_t d = 0; d < kDim; ++d) {
        kv[0 * kDim + d] = __float2bfloat16_rn(k0);
        kv[1 * kDim + d] = __float2bfloat16_rn(k1);
        kv[kLayerStride + 0 * kDim + d] = __float2bfloat16_rn(v0);
        kv[kLayerStride + 1 * kDim + d] = __float2bfloat16_rn(v1);
    }
    std::vector<uint32_t> posv(kRows, pos);
    std::vector<uint32_t> slotv(kRows, 0u);
    std::vector<int32_t> pagesv(kRows, 0);
    std::vector<float> out(qn, 0.f);

    BF *dq = nullptr, *dgate = nullptr, *dkv = nullptr;
    uint32_t *dpos = nullptr, *dslot = nullptr;
    int32_t *dpages = nullptr;
    float *dout = nullptr;
    CHECK(cudaMalloc(&dq, q.size() * sizeof(BF)) == cudaSuccess);
    CHECK(cudaMalloc(&dgate, gate.size() * sizeof(BF)) == cudaSuccess);
    CHECK(cudaMalloc(&dkv, kv.size() * sizeof(BF)) == cudaSuccess);
    CHECK(cudaMalloc(&dpos, posv.size() * sizeof(uint32_t)) == cudaSuccess);
    CHECK(cudaMalloc(&dslot, slotv.size() * sizeof(uint32_t)) == cudaSuccess);
    CHECK(cudaMalloc(&dpages, pagesv.size() * sizeof(int32_t)) == cudaSuccess);
    CHECK(cudaMalloc(&dout, out.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMemcpy(dq, q.data(), q.size() * sizeof(BF), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(dgate, gate.data(), gate.size() * sizeof(BF), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(dkv, kv.data(), kv.size() * sizeof(BF), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(dpos, posv.data(), posv.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(dslot, slotv.data(), slotv.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(dpages, pagesv.data(), pagesv.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess);
    const std::vector<float> out_initv(qn, out_init);
    CHECK(cudaMemcpy(dout, out_initv.data(), out_initv.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

    if (simt) {
        fitq_kernels::gqa_attn_gated_kernel<float><<<dim3(kQHeads, kRows), 128>>>(
            dq, dgate, dkv, dpos, dslot, dpages, dout,
            kRows, kQHeads, kKvHeads, 0u, 1u, 2048u,
            kLayerStride, kPageStride, kAttnScale, nullptr);
    } else {
        fitq_kernels::gqa_attn_gated_tc16_kernel<float><<<dim3(kKvHeads, kRows), 128>>>(
            dq, dgate, dkv, dpos, dslot, dpages, dout,
            kRows, kQHeads, kKvHeads, 0u, 1u, 2048u,
            kLayerStride, kPageStride, kAttnScale);
    }
    CHECK(cudaGetLastError() == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    CHECK(cudaMemcpy(out.data(), dout, out.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaFree(dq) == cudaSuccess);
    CHECK(cudaFree(dgate) == cudaSuccess);
    CHECK(cudaFree(dkv) == cudaSuccess);
    CHECK(cudaFree(dpos) == cudaSuccess);
    CHECK(cudaFree(dslot) == cudaSuccess);
    CHECK(cudaFree(dpages) == cudaSuccess);
    CHECK(cudaFree(dout) == cudaSuccess);
    return out;
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, 0) == cudaSuccess);
    std::printf("device=%s cc=%d.%d\n", prop.name, prop.major, prop.minor);

    const auto single = run_case(0u, 0.f, 0.f, 2.f, 0.f, false);
    size_t bad_single = 0;
    for (float v : single) bad_single += (v != 1.0f);
    std::printf("tc16 single-position: n=%zu out[0]=%.9g not_exact_1=%zu\n",
                single.size(), single[0], bad_single);
    CHECK(bad_single == 0);

    const double r = std::exp(8.0 * double(kAttnScale));
    const double expected_unrounded = 0.5 * (1.0 + 3.0 * r) / (1.0 + r);
    const double p0 = std::exp2(-8.0 * double(kAttnScale) * 1.4426950408889634);
    const double p0_bf = double(__bfloat162float(__float2bfloat16_rn(float(p0))));
    const double expected = 0.5 * (p0_bf * 1.0 + 1.0 * 3.0) / (p0 + 1.0);
    const auto twice = run_case(1u, 0.f, 0.0625f, 1.f, 3.f, false);
    double max_err = 0.0, min_uniform_gap = 1e9;
    size_t nonfinite_tc = 0;
    for (float v : twice) {
        if (!std::isfinite(v)) { ++nonfinite_tc; continue; }
        max_err = std::max(max_err, std::abs(double(v) - expected));
        min_uniform_gap = std::min(min_uniform_gap, std::abs(double(v) - 1.0));
    }
    std::printf("tc16 two-position: n=%zu out[0]=%.9g expected=%.10f unrounded_scalar=%.10f max_abs_err=%.6g min_uniform_gap=%.6g nonfinite=%zu\n",
                twice.size(), twice[0], expected, expected_unrounded, max_err,
                min_uniform_gap, nonfinite_tc);
    CHECK(nonfinite_tc == 0);
    CHECK(max_err <= 1e-4);
    CHECK(min_uniform_gap > 0.1);

    const auto simt = run_case(1u, 0.f, 0.0625f, 1.f, 3.f, true);
    double max_diff = 0.0;
    size_t nonfinite_simt = 0;
    for (size_t i = 0; i < twice.size(); ++i) {
        if (!std::isfinite(twice[i])) continue;
        if (!std::isfinite(simt[i])) { ++nonfinite_simt; continue; }
        max_diff = std::max(max_diff, std::abs(double(twice[i]) - double(simt[i])));
    }
    std::printf("tc16 vs simt: max_abs_diff=%.6g simt_out[0]=%.9g nonfinite_simt=%zu\n",
                max_diff, simt[0], nonfinite_simt);
    CHECK(nonfinite_simt == 0);
    CHECK(max_diff <= 1e-3);

    const auto padded = run_case(UINT32_MAX, 0.f, 0.f, 0.f, 0.f, false, 1.5f);
    size_t nonzero = 0;
    for (float v : padded) nonzero += (v != 0.0f);
    std::printf("tc16 padded row: n=%zu nonzero=%zu (init=1.5)\n", padded.size(), nonzero);
    CHECK(nonzero == 0);

    std::printf("BF16 KV tc16 attention test passed\n");
    return 0;
}
