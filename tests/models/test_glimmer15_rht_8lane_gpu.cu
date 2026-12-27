// Added for the RTX 2080 Ti (sm_75) port.
#include "core/sm80_common.hpp"
#include "quant/rht_kv/rht_kv.cuh"
#include "../core/check.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace hdlab;
namespace rkv = hdlab::quant::rht_kv;
using RhtVector = rkv::Warp<128>;
static_assert(RhtVector::width == 8);

namespace {

__global__ void reduce8_probe(unsigned* out, const unsigned* in) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned mask = (0xffffffffu >> (32u - RhtVector::width))
                        << (lane_id(cta_thread()) & ~(RhtVector::width - 1u));
    out[lane] = sm75::reduce_max_masked(mask, in[lane]);
}

__global__ void kv_store_probe(rkv::Planes<128, 4>* plan, const float* rotated) {
    const unsigned group = (threadIdx.x & 31u) / RhtVector::width;
    const unsigned d = RhtVector::lane() * 16u;
    RhtVector v;
    for (unsigned j = 0; j < 16u; ++j) v.values[j] = rotated[group * 128u + d + j];
    v.store_rotated<4>(*plan, group);
}

__global__ void kv_load_probe(const rkv::Planes<128, 4>* plan, float* decoded) {
    const unsigned group = (threadIdx.x & 31u) / RhtVector::width;
    const unsigned d = RhtVector::lane() * 16u;
    RhtVector w;
    const bool ok = w.load_rotated(*plan, group);
    for (unsigned j = 0; j < 16u; ++j) decoded[group * 128u + d + j] = ok ? w.values[j] : NAN;
}

std::vector<float> make_group(unsigned g) {
    std::vector<float> x(128u);
    for (unsigned i = 0; i < 128u; ++i) x[i] = (i & 1u) ? 0.25f : -0.125f;
    if (g == 0) { x[3] = 1.0f; x[4] = -0.5f; }              // positive maximum 1.0
    if (g == 1) x[5] = -2.5f;                                // negative maximum magnitude 2.5
    if (g == 2) { x[100] = 5.25f; x[7] = -3.0f; }            // positive maximum 5.25
    if (g == 3) { x[127] = -7.0f; x[126] = 6.0f; }           // negative maximum magnitude 7.0
    return x;
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, 0) == cudaSuccess);
    std::printf("device=%s cc=%d.%d\n", prop.name, prop.major, prop.minor);

    // A: four 8-lane groups with different sign/magnitude maxima.
    std::vector<unsigned> in(32u, 0u);
    std::vector<unsigned> scalar(32u, 0u);
    for (unsigned g = 0; g < 4u; ++g) {
        for (unsigned l = 0; l < 8u; ++l) {
            const unsigned lane = g * 8u + l;
            float f = (l & 1u) ? -0.5f : 0.125f;
            if (g == 0 && l == 5) f = 3.0f;
            if (g == 1 && l == 1) f = -4.5f;
            if (g == 2 && l == 7) f = 5.5f;
            if (g == 3 && l == 0) f = -7.25f;
            in[lane] = std::bit_cast<uint32_t>(f) & 0x7fffffffu;
        }
        unsigned peak = 0u;
        for (unsigned l = 0; l < 8u; ++l) peak = std::max(peak, in[g * 8u + l]);
        for (unsigned l = 0; l < 8u; ++l) scalar[g * 8u + l] = peak;
    }
    unsigned *din = nullptr, *dout = nullptr;
    CHECK(cudaMalloc(&din, 32u * sizeof(unsigned)) == cudaSuccess);
    CHECK(cudaMalloc(&dout, 32u * sizeof(unsigned)) == cudaSuccess);
    CHECK(cudaMemcpy(din, in.data(), 32u * sizeof(unsigned), cudaMemcpyHostToDevice) == cudaSuccess);
    reduce8_probe<<<1, 32>>>(dout, din);
    CHECK(cudaGetLastError() == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<unsigned> got(32u, 0u);
    CHECK(cudaMemcpy(got.data(), dout, 32u * sizeof(unsigned), cudaMemcpyDeviceToHost) == cudaSuccess);
    unsigned mismatches = 0u;
    for (unsigned i = 0; i < 32u; ++i) mismatches += (got[i] != scalar[i]);
    std::printf("reduce8 four-group: group_max=(%u,%u,%u,%u) scalar_mismatch=%u\n",
                got[0], got[8], got[16], got[24], mismatches);
    CHECK(mismatches == 0u);
    CHECK(got[0] < got[8] && got[8] < got[16] && got[16] < got[24]);

    // B: real Warp<128>::store_rotated / load_rotated with four groups.
    std::vector<float> rotated(4u * 128u);
    for (unsigned g = 0; g < 4u; ++g) {
        const auto x = make_group(g);
        std::memcpy(rotated.data() + g * 128u, x.data(), 128u * sizeof(float));
    }
    rkv::Planes<128, 4>* dplan = nullptr;
    float* drot = nullptr;
    float* ddec = nullptr;
    CHECK(cudaMalloc(&dplan, sizeof(rkv::Planes<128, 4>)) == cudaSuccess);
    CHECK(cudaMalloc(&drot, rotated.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&ddec, rotated.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMemset(dplan, 0, sizeof(rkv::Planes<128, 4>)) == cudaSuccess);
    CHECK(cudaMemcpy(drot, rotated.data(), rotated.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

    kv_store_probe<<<1, 32>>>(dplan, drot);
    CHECK(cudaGetLastError() == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    rkv::Planes<128, 4> plan{};
    CHECK(cudaMemcpy(&plan, dplan, sizeof(plan), cudaMemcpyDeviceToHost) == cudaSuccess);
    unsigned scale_eq = 0u, code_eq = 0u;
    for (unsigned g = 0; g < 4u; ++g) {
        const auto x = make_group(g);
        float amax = 0.f;
        for (unsigned i = 0; i < 128u; ++i) amax = std::max(amax, std::abs(x[i]));
        const float scale_expected = amax / 127.f;
        int8_t q[128];
        float scale_ref = 0.f;
        CHECK(rkv::quantize<128>(x.data(), q, scale_ref) != false);
        scale_eq += (std::memcmp(&plan.scale[g], &scale_expected, sizeof(float)) == 0);
        code_eq += (std::memcmp(plan.data[g], q, 128u) == 0 && plan.scale[g] == scale_ref);
    }
    std::printf("kv store four-group: scale_bit_equal=%u/4 codes_equal=%u/4 scales=(%.9g,%.9g,%.9g,%.9g)\n",
                scale_eq, code_eq, plan.scale[0], plan.scale[1], plan.scale[2], plan.scale[3]);
    CHECK(scale_eq == 4u);
    CHECK(code_eq == 4u);

    kv_load_probe<<<1, 32>>>(dplan, ddec);
    CHECK(cudaGetLastError() == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<float> decoded(rotated.size(), 0.f);
    CHECK(cudaMemcpy(decoded.data(), ddec, decoded.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    float worst = 0.f;
    unsigned nonfinite = 0u;
    for (unsigned g = 0; g < 4u; ++g) {
        const auto x = make_group(g);
        for (unsigned i = 0; i < 128u; ++i) {
            const float y = decoded[g * 128u + i];
            const float e = std::abs(y - x[i]) / plan.scale[g];
            if (!std::isfinite(y) || !std::isfinite(e)) {
                ++nonfinite;
                continue;
            }
            worst = std::max(worst, e);
        }
    }
    std::printf("kv load four-group: max_abs_err_in_scales=%.9g nonfinite=%u (bound 0.51)\n", worst, nonfinite);
    CHECK(nonfinite == 0u);
    CHECK(worst <= 0.51f);

    CHECK(cudaFree(din) == cudaSuccess);
    CHECK(cudaFree(dout) == cudaSuccess);
    CHECK(cudaFree(dplan) == cudaSuccess);
    CHECK(cudaFree(drot) == cudaSuccess);
    CHECK(cudaFree(ddec) == cudaSuccess);
    std::printf("RHT 8-lane reduction and KV test passed\n");
    return 0;
}
