// Added for the RTX 2080 Ti (sm_75) port.
#include "check.hpp"
#include "quant/fitq10/fitq10_sm80.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace hdlab;
using namespace hdlab::fitq10;

namespace {

constexpr uint32_t kK2[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};

uint32_t word_le(const uint8_t* p) {
    return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}

uint32_t stream_bit(const uint8_t* tile, uint32_t b) {
    return (word_le(tile + 4u * (b / 32u)) >> (31u - b % 32u)) & 1u;
}

uint32_t window32(const uint8_t* tile, uint32_t t) {
    constexpr int ring = 512;
    const int pos = int((t + 1) * 8) - 32;
    uint32_t x = 0;
    for (int j = 0; j < 32; ++j) {
        const int b = pos + j < 0 ? pos + j + ring : pos + j;
        x = (x << 1) | stream_bit(tile, uint32_t(b));
    }
    return x;
}

uint8_t t2_symbol(const uint8_t* tile, uint32_t r16, uint32_t c16) {
    const uint32_t t = r16 * 4u + c16 / 4u;
    const uint32_t a = window32(tile, t) * kK2[t % 4u];
    const uint32_t q = a + (a & 0x87878787u) * 0x11u;
    return uint8_t((q >> (8u * (c16 % 4u))) & 0xFFu);
}

float fmul_rn(float a, float b) { volatile float r = a * b; return r; }
float fdiv_rn(float a, float b) { volatile float r = a / b; return r; }
float fsub_rn(float a, float b) { volatile float r = a - b; return r; }

float row_amax(const float* x, unsigned k) {
    float m = 0.0f;
    for (unsigned j = 0; j < k; ++j) m = std::fmax(m, std::fabs(x[j]));
    return m;
}

int quantize_cpu(float y, float amax) {
    if (!amax) return 0;
    return int(std::nearbyintf(fdiv_rn(fmul_rn(127.0f, y), amax)));
}

template<class T>
struct Buf {
    T* p{};
    explicit Buf(size_t n) { CHECK(cudaMallocManaged(&p, n * sizeof(T)) == cudaSuccess); }
    Buf(const Buf&) = delete;
    ~Buf() { CHECK(cudaFree(p) == cudaSuccess); }
};

void run(unsigned m, unsigned k, unsigned n, unsigned seed, unsigned& total_out) {
    const float centre = 126.35546875f;

    Sm80Weight w{};
    w.layout = {m, k, Code::t2};
    w.rot_in = 1;
    w.rot_out = 1;
    w.g = 1.0f;
    w.has_row_sum = false;

    std::mt19937 rng(seed);
    const unsigned trows = m / 16, tcols = k / 16;
    std::vector<uint8_t> canon(size_t(trows) * tcols * 64);
    for (auto& b : canon) b = uint8_t(rng());

    std::vector<uint8_t> sym(size_t(m) * k);
    for (unsigned r = 0; r < m; ++r)
        for (unsigned c = 0; c < k; ++c) {
            const uint8_t* tile = &canon[(size_t(r / 16) * tcols + c / 16) * 64];
            sym[size_t(r) * k + c] = t2_symbol(tile, r % 16, c % 16);
        }

    const uint32_t words = 16u;
    std::vector<uint8_t> host_w(size_t(w.bytes()), 0u);
    for (unsigned nb = 0; nb < w.layout.n_tiles(); ++nb) {
        const unsigned lanes = w.layout.lanes(nb);
        for (unsigned kt = 0; kt < w.layout.k_tiles(); ++kt) {
            for (unsigned lane = 0; lane < lanes; ++lane) {
                const unsigned tr = 8 * nb + lane / 4, tc = 4 * kt + lane % 4;
                const uint8_t* tile = &canon[(size_t(tr) * tcols + tc) * 64];
                for (unsigned p = 0; p < words / 4; ++p)
                    std::memcpy(&host_w[w.layout.offset(nb, kt) + 16 * (p * lanes + lane)],
                                tile + 16 * p, 16);
            }
        }
    }
    for (unsigned r = 0; r < m; ++r) {
        host_w[w.layout.bytes() + 2 * r] = 0x00;
        host_w[w.layout.bytes() + 2 * r + 1] = 0x3C;
    }

    std::vector<float> xv(size_t(n) * k);
    for (unsigned t = 0; t < n; ++t) {
        for (unsigned j = 0; j < k; ++j) xv[size_t(t) * k + j] = float(int(rng() % 2049) - 1024) / 1024.0f;
        xv[size_t(t) * k + 0] = 1.0f;
        xv[size_t(t) * k + 1] = -1.0f;
        xv[size_t(t) * k + 2] = 0.5f;
        xv[size_t(t) * k + 3] = -0.5f;
    }

    Buf<float> d_in(xv.size());
    Buf<float> d_out(size_t(n) * m);
    Buf<uint8_t> d_w(host_w.size());
    std::memcpy(d_in.p, xv.data(), xv.size() * sizeof(float));
    std::memcpy(d_w.p, host_w.data(), host_w.size());
    std::memset(d_out.p, 0xFF, size_t(n) * m * sizeof(float));

    w.data = d_w.p;
    MatrixView in{d_in.p, uint64_t(n) * k * 4, uint64_t(k) * 4, n, k, 16, Dtype::F32};
    MatrixView out{d_out.p, uint64_t(n) * m * 4, uint64_t(m) * 4, n, m, 4, Dtype::F32};
    SegTab tab;
    CHECK(tab.append(w.group(1, 0, 0), {w, out}) == DispatchStatus::Ok);
    const LaunchOptions opt{Mode::Strict, 1};
    const uint64_t ws_bytes = workspace_bytes(tab, opt);
    CHECK(ws_bytes > 0);
    Buf<uint8_t> d_ws(ws_bytes);
    std::memset(d_ws.p, 0xA5, ws_bytes);
    cudaStream_t stream{};
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
    CHECK(integer_mma(in, tab, {d_ws.p, ws_bytes, stream}, opt) == DispatchStatus::Ok);
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
    CHECK(cudaStreamDestroy(stream) == cudaSuccess);

    std::vector<float> ref(size_t(n) * m);
    std::vector<int> xq(k);
    for (unsigned t = 0; t < n; ++t) {
        const float* xrow = &xv[size_t(t) * k];
        const float amax = row_amax(xrow, k);
        CHECK(amax == 1.0f);
        int sum = 0;
        for (unsigned j = 0; j < k; ++j) {
            const int q = quantize_cpu(xrow[j], amax);
            xq[j] = q;
            sum += q;
        }
        for (unsigned r = 0; r < m; ++r) {
            int64_t acc = 0;
            for (unsigned j = 0; j < k; ++j) acc += int64_t(sym[size_t(r) * k + j]) * int64_t(xq[j]);
            CHECK(acc > -(int64_t(1) << 24) && acc < (int64_t(1) << 24));
            ref[size_t(t) * m + r] = fsub_rn(float(acc), fmul_rn(centre, float(sum)));
        }
    }

    unsigned bad = 0, nonzero = 0;
    double worst = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        uint32_t gb = 0, rb = 0;
        std::memcpy(&gb, &d_out.p[i], 4);
        std::memcpy(&rb, &ref[i], 4);
        if (gb != rb) {
            ++bad;
            worst = std::max(worst, double(std::fabs(double(d_out.p[i]) - double(ref[i]))));
        }
        if (d_out.p[i] != 0.0f) ++nonzero;
    }
    std::printf("t2 GPU integer vs CPU: m=%u k=%u tokens=%u outputs=%zu nonzero=%u mismatches=%u max_diff=%g\n",
                m, k, n, ref.size(), nonzero, bad, worst);
    CHECK(bad == 0u);
    CHECK(nonzero == ref.size());
    total_out += unsigned(ref.size());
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
    CHECK(init_sm80() == DispatchStatus::Ok);
    unsigned total = 0;
    run(256, 128, 1, 101, total);
    run(256, 128, 8, 102, total);
    run(256, 128, 16, 103, total);
    run(128, 192, 17, 104, total);
    run(384, 128, 33, 105, total);
    run(128, 256, 5, 106, total);
    run(128, 128, 70, 107, total);
    std::printf("outputs_checked=%u\n", total);
    std::printf("SM75 t2 GPU integer path vs independent CPU inner product test passed\n");
    return 0;
}
