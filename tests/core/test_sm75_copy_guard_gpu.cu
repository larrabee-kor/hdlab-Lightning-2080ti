// Added for the RTX 2080 Ti (sm_75) port.
#include "core/sm80_common.hpp"
#include "check.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

constexpr int kSmem = 224;

__global__ void copy_probe(uint8_t* out, const uint8_t* src) {
    __shared__ __align__(16) uint8_t s[kSmem];
    for (int i = threadIdx.x; i < kSmem; i += blockDim.x) s[i] = 0x5Au;
    __syncthreads();
    const int t = threadIdx.x;
    if (t == 0) hdlab::sm75::cp_async16(s + 16, src);
    if (t == 1) hdlab::sm75::cp_async16_zfill(s + 64, src + 16, 8);
    if (t == 2) hdlab::sm75::cp_async16_zfill(s + 112, src + 32, 0);
    if (t == 0) hdlab::sm75::cp_async16(s + 160, src);
    if (t == 1) hdlab::sm75::cp_async16(s + 176, src + 16);
    if (t == 2) hdlab::sm75::cp_async16_zfill(s + 192, src + 32, 8);
    hdlab::sm75::cp_commit();
    hdlab::sm75::cp_wait<1>();
    hdlab::sm75::cp_wait<0>();
    __syncthreads();
    for (int i = threadIdx.x; i < kSmem; i += blockDim.x) out[i] = s[i];
    if (t == 0) {
#if defined(__CUDA_ARCH__)
        out[kSmem] = uint8_t(__CUDA_ARCH__ >= 800 ? 1 : 0);
#else
        out[kSmem] = uint8_t(255);
#endif
    }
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

    std::vector<uint8_t> src_host(64, 0u);
    for (int i = 0; i < 48; ++i) src_host[i] = uint8_t(3 + i * 7);
    std::vector<uint8_t> expected(kSmem, 0x5Au);
    for (int i = 0; i < 16; ++i) expected[16 + i] = src_host[i];
    for (int i = 0; i < 8; ++i) expected[64 + i] = src_host[16 + i];
    for (int i = 8; i < 16; ++i) expected[64 + i] = 0u;
    for (int i = 0; i < 16; ++i) expected[112 + i] = 0u;
    for (int i = 0; i < 40; ++i) expected[160 + i] = src_host[i];
    for (int i = 8; i < 16; ++i) expected[192 + i] = 0u;

    uint8_t* dsrc = nullptr;
    uint8_t* dout = nullptr;
    CHECK(cudaMalloc(&dsrc, 64) == cudaSuccess);
    CHECK(cudaMalloc(&dout, kSmem + 1) == cudaSuccess);
    CHECK(cudaMemcpy(dsrc, src_host.data(), 64, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemset(dout, 0xEE, kSmem + 1) == cudaSuccess);

    copy_probe<<<1, 32>>>(dout, dsrc);
    CHECK(cudaGetLastError() == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<uint8_t> got(kSmem + 1, 0u);
    CHECK(cudaMemcpy(got.data(), dout, got.size(), cudaMemcpyDeviceToHost) == cudaSuccess);

    unsigned bad = 0u;
    const char* name = "other";
    for (int i = 0; i < kSmem; ++i) {
        if (got[i] != expected[i]) {
            if (i >= 16 && i < 32) name = "cp_async16_full";
            else if (i >= 64 && i < 80) name = "zfill8";
            else if (i >= 112 && i < 128) name = "zfill0";
            else if (i >= 160 && i < 208) name = "partial40";
            else name = "guard";
            ++bad;
        }
    }
    unsigned guard_bad = 0u;
    for (int i = 0; i < kSmem; ++i) {
        const bool written = (i >= 16 && i < 32) || (i >= 64 && i < 80) || (i >= 112 && i < 128) ||
                             (i >= 160 && i < 208);
        if (!written && got[i] != 0x5Au) ++guard_bad;
    }
    std::printf("copy/zfill: checks=%d mismatches=%u guard_mismatches=%u first_bad=%s sm75_branch_flag=%u\n",
                kSmem, bad, guard_bad, bad ? name : "none", unsigned(got[kSmem]));
    CHECK(bad == 0u);
    CHECK(guard_bad == 0u);
    CHECK(got[kSmem] == 0u);
    CHECK(cudaFree(dsrc) == cudaSuccess);
    CHECK(cudaFree(dout) == cudaSuccess);
    std::printf("SM75 copy/zfill boundary and guard test passed\n");
    return 0;
}
