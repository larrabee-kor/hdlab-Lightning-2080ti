// Modified for the RTX 2080 Ti (sm_75) measurements.
// Minimal harness that repeats the test_glimmer15_e1 bench calls through the
// same glimmer15::Driver::forward_raw path, with one addition the original
// tool lacks: an explicit ArenaConfigC pages value (HDLAB_TEST_PAGES) so the
// t3 profile that the worker plans fits an 11 GB card. The original bench's
// auto-sizing keeps a 1 GiB reserve and fails for t3 on this GPU.
// Mode "bench" is the original bench block (batch sweep + prefill).
// Mode "p16" prefills a P=16 prompt and times steady-state decode.
#include "core/platform_os.hpp"
#include "models/muse_glimmer15/glimmer15_driver.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <string>
#include <vector>

using namespace hdlab;

static bool env_u32(const char* name, uint32_t& value) {
    const char* str = std::getenv(name);
    if (!str) return true;
    const char* end = str + std::strlen(str);
    const auto result = std::from_chars(str, end, value);
    if (result.ec == std::errc{} && result.ptr == end) return true;
    std::fprintf(stderr, "Expected a uint32 for %s, got '%s'\n", name, str);
    return false;
}

static bool env_u64(const char* name, uint64_t& value) {
    const char* str = std::getenv(name);
    if (!str) return true;
    const char* end = str + std::strlen(str);
    const auto result = std::from_chars(str, end, value);
    if (result.ec == std::errc{} && result.ptr == end) return true;
    std::fprintf(stderr, "Expected a uint64 for %s, got '%s'\n", name, str);
    return false;
}

static bool env_flag(const char* name) {
    const char* value = std::getenv(name);
    return value && std::strcmp(value, "1") == 0;
}

static bool env_list(const char* name, std::vector<uint32_t>& values) {
    const char* str = std::getenv(name);
    if (!str) return true;
    const char* end = str + std::strlen(str);
    const char* p = str;
    for (;;) {
        uint32_t value;
        const auto result = std::from_chars(p, end, value);
        if (result.ec != std::errc{} || (result.ptr != end && *result.ptr != ',')) {
            std::fprintf(stderr, "Expected a comma-separated uint32 list for %s, got '%s'\n", name, str);
            return false;
        }
        values.push_back(value);
        if (result.ptr == end) return true;
        p = result.ptr + 1;
    }
}

#ifndef _MSC_VER
extern "C" void hdlab_alloc_guard_arm() __attribute__((weak));
extern "C" void hdlab_alloc_guard_disarm() __attribute__((weak));
extern "C" unsigned long long hdlab_alloc_guard_calls() __attribute__((weak));

struct AllocationCheck {
    bool active{};
    uint64_t initial{};
    void arm() {
        if (hdlab_alloc_guard_arm && hdlab_alloc_guard_disarm && hdlab_alloc_guard_calls) {
            initial = hdlab_alloc_guard_calls();
            hdlab_alloc_guard_arm();
            active = true;
        }
    }
    uint64_t finish() {
        if (!active) return 0;
        hdlab_alloc_guard_disarm();
        active = false;
        return hdlab_alloc_guard_calls() - initial;
    }
    ~AllocationCheck() { finish(); }
};
#else
struct AllocationCheck {
    void arm() {}
    uint64_t finish() { return 0; }
};
#endif

static bool log_memory(const char* stage, size_t& free_bytes) {
    size_t total{};
    const auto result = cudaMemGetInfo(&free_bytes, &total);
    if (result != cudaSuccess) {
        std::fprintf(stderr, "cudaMemGetInfo stage=%s failed: %s\n", stage, cudaGetErrorString(result));
        return false;
    }
    std::printf("cudaMemGetInfo stage=%s free_bytes=%zu total_bytes=%zu\n", stage, free_bytes, total);
    std::fflush(stdout);
    return true;
}

static constexpr int32_t kPrompt[16] = {
    200000, 123, 456, 789, 1011, 1213, 1415, 1617,
    1819, 2021, 2223, 2425, 2627, 2829, 3031, 3133};

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr,
                     "Usage: %s <checkpoint_dir> bench <iters> | p16 [B=1] [warmup=5] [iters=50]\n",
                     argv[0]);
        return 2;
    }
    const std::string ckpt = argv[1];
    const std::string mode = argv[2];
    if (mode != "bench" && mode != "p16") {
        std::fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
        return 2;
    }
    const uint32_t bench_iters = mode == "bench" && argc >= 4 ? uint32_t(std::atoi(argv[3])) : 50u;
    const uint32_t p16_batch = mode == "p16" && argc >= 4 ? uint32_t(std::atoi(argv[3])) : 1u;
    const uint32_t p16_warmup = mode == "p16" && argc >= 5 ? uint32_t(std::atoi(argv[4])) : 5u;
    const uint32_t p16_iters = mode == "p16" && argc >= 6 ? uint32_t(std::atoi(argv[5])) : 50u;

    glimmer15::DriverOptions opts;
    opts.checkpoint_dir = ckpt;
    opts.exec_mode = ExecMode::Fast;
    opts.int4_mode = qlinear::Int4Mode::W4A8;
    opts.prefer_env_int4_mode = false;
    opts.trace = nullptr;

    glimmer15::Driver drv(opts);
    auto open = abi::record<OpenC>();
    open.generation = 1;
    open.device_count = 1;
    int32_t dev_id = 0;
    open.device_ids = &dev_id;
    DeviceC dev_info = abi::record<DeviceC>();
    ProbeC probe = abi::record<ProbeC>();
    probe.device_capacity = 1;
    probe.devices = &dev_info;
    auto g = abi::record<GroupC>();

    size_t available{}, sealed_free{}, bench_free{};
    if (cudaSetDevice(dev_id) != cudaSuccess || !log_memory("before_probe", available)) return 1;
    auto st = drv.probe(open, g, probe);
    if (st.code) { std::fprintf(stderr, "probe failed: %s\n", st.message); return 1; }
    if (!log_memory("after_probe", available)) return 1;

    const bool small_vram = dev_info.total_bytes <= (20ull << 30);
    auto ac = abi::record<ArenaConfigC>();
    ac.n_active = small_vram ? 4 : 16;
    ac.n_pm = 1;
    ac.n_transit = 1;
    ac.chunk_tokens = small_vram ? 512 : 1024;
    ac.logits_rows = small_vram ? 8 : 64;
    uint32_t guard_mib = 512;
    uint64_t pages = 0;
    if (!env_u32("HDLAB_TEST_N_ACTIVE", ac.n_active) ||
        !env_u32("HDLAB_TEST_N_PM", ac.n_pm) ||
        !env_u32("HDLAB_TEST_N_TRANSIT", ac.n_transit) ||
        !env_u32("HDLAB_TEST_GUARD_MIB", guard_mib) ||
        !env_u32("HDLAB_TEST_CHUNK", ac.chunk_tokens) ||
        !env_u32("HDLAB_TEST_LOGITS_ROWS", ac.logits_rows) ||
        !env_u64("HDLAB_TEST_PAGES", pages)) return 2;
    ac.pages = pages;
    ac.guard_bytes = uint64_t(guard_mib) << 20;
    const uint32_t max_slots = ac.n_active + ac.n_pm + ac.n_transit;
    const uint32_t chunk_rows = std::max(32u, ac.chunk_tokens ? ac.chunk_tokens : 1024u);

    RankCapsC rc = abi::record<RankCapsC>();
    ArenaLayoutC layout = abi::record<ArenaLayoutC>();
    layout.rank_capacity = 1;
    layout.ranks = &rc;
    auto caps = abi::record<ModelCapsC>();
    auto quoted = abi::record<RankCapsC>();
    caps.rank_capacity = 1;
    caps.ranks = &quoted;
    st = drv.query(g, ac, caps);
    if (st.code) { std::fprintf(stderr, "query failed: %s\n", st.message); return 1; }
    if (mode == "p16" && (p16_batch > max_slots || p16_batch > ac.logits_rows)) {
        std::fprintf(stderr, "B=%u exceeds max_slots=%u or logits_rows=%u\n", p16_batch, max_slots, ac.logits_rows);
        return 2;
    }
    auto t_load0 = std::chrono::steady_clock::now();
    st = drv.init(g, ac, caps.layout_id, layout);
    if (st.code) { std::fprintf(stderr, "init failed: %s\n", st.message); return 1; }
    st = drv.seal(g);
    if (st.code) { std::fprintf(stderr, "seal failed: %s\n", st.message); return 1; }
    if (!log_memory("after_init_seal", sealed_free)) return 1;
    AllocationCheck guard;
    guard.arm();
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    std::printf("Init+Seal OK in %.2fs: W=%.2f MiB F=%.2f MiB C=%.2f MiB S_slot=%.2f MiB kv_pages=%llu (%llu tok)\n",
                load_s, rc.W / 1048576.0, rc.F / 1048576.0, rc.C / 1048576.0,
                rc.S_slot / 1048576.0, (unsigned long long)rc.page_count,
                (unsigned long long)(rc.page_count * 64u));
    std::printf("Arena: n_active=%u n_pm=%u n_transit=%u chunk_tokens=%u logits_rows=%u guard_mib=%u pages=%llu context_tokens=%u\n",
                ac.n_active, ac.n_pm, ac.n_transit, ac.chunk_tokens, ac.logits_rows, guard_mib,
                (unsigned long long)rc.page_count, caps.context_tokens);

    std::string err;
    if (mode == "bench") {
        std::vector<uint32_t> batches;
        if (!env_list("HDLAB_TEST_BATCHES", batches)) return 2;
        if (batches.empty()) {
            batches = {1};
            const uint32_t limit = std::min(max_slots, ac.logits_rows);
            if (limit >= 4) batches.push_back(limit >= 8 ? 8 : 4);
            if (limit >= 16) batches.push_back(16);
        }
        // Original test_glimmer15_e1 bench block (identical call sequence/output).
        auto bench_batch = [&](uint32_t B, int warmup, int iters) {
            if (!B || B > max_slots || B > ac.logits_rows || B > chunk_rows) {
                std::printf("[SKIP] B=%u (min=1 max_slots=%u logits_rows=%u)\n", B, max_slots, ac.logits_rows);
                return true;
            }
            std::vector<int32_t> bt(B, 100);
            std::vector<uint32_t> bp(B, 128), bs(B);
            std::vector<int32_t> bo(B);
            const uint32_t span = 1u;  // fitq => distinct_slots in the original bench
            for (uint32_t i = 0; i < B; ++i) bs[i] = i / span;
            for (int i = 0; i < warmup; ++i) {
                for (uint32_t j = 0; j < B; ++j) bp[j] = 128 + i + j % span;
                if (!drv.forward_raw(bt.data(), bp.data(), bs.data(), B, true, bo.data(), nullptr, &err)) {
                    std::fprintf(stderr, "bench decode failed: %s\n", err.c_str());
                    return false;
                }
            }
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) {
                for (uint32_t j = 0; j < B; ++j) bp[j] = 200 + i + j % span;
                if (!drv.forward_raw(bt.data(), bp.data(), bs.data(), B, true, bo.data(), nullptr, &err)) return false;
            }
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const double ms = (s * 1000.0) / iters;
            std::printf("  [BENCH] %-12s B=%-4u  %.3f ms/step  total=%.2f tok/s  per_user=%.2f tok/s\n",
                        "decode", B, ms, double(B) * iters / s, double(iters) / s);
            return true;
        };
        auto bench_prefill = [&](uint32_t plen, int warmup, int iters) {
            std::vector<int32_t> pt(plen, 100);
            std::vector<uint32_t> pp(plen), ps(plen, 0);
            int32_t bo = 0;
            for (uint32_t i = 0; i < plen; ++i) pp[i] = i;
            for (int i = 0; i < warmup; ++i)
                if (!drv.forward_raw(pt.data(), pp.data(), ps.data(), plen, false, &bo, nullptr, &err)) return false;
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i)
                if (!drv.forward_raw(pt.data(), pp.data(), ps.data(), plen, false, &bo, nullptr, &err)) return false;
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("  [BENCH] %-12s P=%-4u  %.2f ms TTFT  %.1f tok/s\n",
                        "prefill", plen, (s * 1000.0) / iters, (plen * iters) / s);
            return true;
        };
        bool ok = true;
        if (bench_iters > 0) {
            for (uint32_t B : batches) {
                const int iters = B == 1 ? int(bench_iters) : std::max(5, int(bench_iters) / 2);
                ok = bench_batch(B, B == 1 ? 5 : 3, iters);
                if (!ok) break;
            }
            if (ok && !env_flag("HDLAB_TEST_SKIP_PREFILL")) {
                ok = bench_prefill(std::min(chunk_rows, 512u), 2, 5);
                if (ok && chunk_rows >= 1024) ok = bench_prefill(1024, 2, 5);
            }
            if (!ok) std::fprintf(stderr, "benchmark forward failed: %s\n", err.c_str());
        }
        if (!ok) return 1;
    } else {
        std::vector<uint32_t> pos(16), slot(16);
        for (uint32_t i = 0; i < 16; ++i) pos[i] = i;
        std::vector<int32_t> next(p16_batch);
        for (uint32_t s = 0; s < p16_batch; ++s) {
            for (uint32_t i = 0; i < 16; ++i) slot[i] = s;
            if (!drv.forward_raw(kPrompt, pos.data(), slot.data(), 16, false, &next[s], nullptr, &err)) {
                std::fprintf(stderr, "prefill slot %u failed: %s\n", s, err.c_str());
                return 1;
            }
        }
        std::vector<uint32_t> dpos(p16_batch), dslot(p16_batch);
        for (uint32_t s = 0; s < p16_batch; ++s) dslot[s] = s;
        std::vector<int32_t> out(p16_batch);
        auto t0 = std::chrono::steady_clock::now();
        for (uint32_t it = 0; it < p16_warmup + p16_iters; ++it) {
            for (uint32_t s = 0; s < p16_batch; ++s) dpos[s] = 16u + it;
            if (!drv.forward_raw(next.data(), dpos.data(), dslot.data(), p16_batch, true, out.data(), nullptr, &err)) {
                std::fprintf(stderr, "decode step %u failed: %s\n", it, err.c_str());
                return 1;
            }
            next = out;
            if (it + 1 == p16_warmup) t0 = std::chrono::steady_clock::now();
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const double ms = s * 1000.0 / p16_iters;
        std::printf("[BENCH-P16] B=%u P=16 warmup=%u iters=%u  %.3f ms/step  total=%.2f tok/s  per_user=%.2f tok/s\n",
                    p16_batch, p16_warmup, p16_iters, ms,
                    double(p16_batch) * p16_iters / s, double(p16_iters) / s);
    }
    const auto calls = std::max(guard.finish(), drv.post_seal_alloc_calls());
    if (!log_memory("after_bench", bench_free)) return 1;
    std::printf("post_seal delta_bytes=%lld (positive means less free memory)\n",
                static_cast<long long>(sealed_free) - static_cast<long long>(bench_free));
    std::printf("post_seal_alloc_calls=%llu\n", static_cast<unsigned long long>(calls));
    drv.shutdown(g);
    return calls == 0 ? 0 : 1;
}
