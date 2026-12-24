#include "hdc_kernel.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

namespace {

double percentile(std::vector<double>& v, double p) {
    std::sort(v.begin(), v.end());
    const size_t idx = static_cast<size_t>(std::min<double>(
        static_cast<double>(v.size() - 1),
        std::floor(p * static_cast<double>(v.size()))
    ));
    return v[idx];
}

}  // namespace

int main() {
    constexpr size_t kDim = 10000;
    constexpr size_t kBytes = kDim / 8;
    constexpr size_t kBins = 10;
    constexpr size_t kWindow = 5;
    constexpr size_t kSteps = 10000;

    std::mt19937_64 rng(2026);
    auto rand_vec = [&]() {
        std::vector<uint8_t> v(kBytes);
        for (auto& b : v) {
            b = static_cast<uint8_t>(rng() & 0xFFu);
        }
        return v;
    };

    // 1. Verify XOR invertibility
    const auto role = rand_vec();
    const auto val = rand_vec();
    std::vector<uint8_t> bound(kBytes), unwound(kBytes);
    hdc_bind(role.data(), val.data(), bound.data(), kBytes);
    hdc_bind(bound.data(), role.data(), unwound.data(), kBytes);
    assert(hdc_hamming_distance(val.data(), unwound.data(), kBytes) == 0.0);

    // 2. Verify cyclic permutation invertibility & non-commutativity
    std::vector<uint8_t> p1(kBytes), p_back(kBytes);
    hdc_permute(val.data(), p1.data(), kBytes, 13);
    hdc_permute(p1.data(), p_back.data(), kBytes, -13);
    assert(hdc_hamming_distance(val.data(), p_back.data(), kBytes) == 0.0);
    assert(std::abs(hdc_hamming_distance(val.data(), p1.data(), kBytes) - 0.5) < 0.03);

    // 3. Benchmark full 10,000-bit supervisor step() hot path
    std::vector<uint8_t> bound_torque(kBins * kBytes);
    std::vector<uint8_t> bound_accel(kBins * kBytes);
    for (auto& b : bound_torque) b = static_cast<uint8_t>(rng() & 0xFFu);
    for (auto& b : bound_accel) b = static_cast<uint8_t>(rng() & 0xFFu);
    const auto role_absence = rand_vec();
    const auto nominal_sig = rand_vec();

    HDCSupervisorHandle* sup = hdc_supervisor_create(
        kBytes, kWindow, static_cast<int32_t>(kBins),
        0.32, -50.0, 50.0, -10.0, 10.0, 8, 2,
        bound_torque.data(), bound_accel.data(),
        role_absence.data(), nominal_sig.data()
    );
    assert(sup != nullptr);

    std::vector<uint8_t> absence_buf(kBytes);
    std::vector<double> latencies_us;
    latencies_us.reserve(kSteps);

    // Warmup
    for (size_t i = 0; i < 200; ++i) {
        hdc_supervisor_step(sup, 40.0, 0.5, static_cast<double>(i) * 0.001, 0, 0.0, absence_buf.data());
    }

    // Measured run (10,000 steps = 10 seconds of 1,000 Hz telemetry)
    for (size_t i = 0; i < kSteps; ++i) {
        const double eff = (i % 100 == 99) ? -30.0 : 40.0;
        const auto res = hdc_supervisor_step(
            sup, eff, 0.5, static_cast<double>(200 + i) * 0.001, 0, 0.0, absence_buf.data()
        );
        latencies_us.push_back(res.latency_us);
    }

    hdc_supervisor_destroy(sup);

    const double mean_us = std::accumulate(latencies_us.begin(), latencies_us.end(), 0.0) /
                           static_cast<double>(latencies_us.size());
    const double p50 = percentile(latencies_us, 0.50);
    const double p95 = percentile(latencies_us, 0.95);
    const double p99 = percentile(latencies_us, 0.99);

    std::printf("=== Native C++20 HDC Reflex Kernel Benchmark ===\n");
    std::printf("SIMD Backend : %s\n", hdc_simd_backend());
    std::printf("Vector Dim   : %zu bits (%zu bytes) | Window: %zu\n", kDim, kBytes, kWindow);
    std::printf("Steps        : %zu (1,000 Hz telemetry)\n", kSteps);
    std::printf("Latency (us) : mean=%.3f | p50=%.3f | p95=%.3f | p99=%.3f\n", mean_us, p50, p95, p99);
    std::printf("Throughput   : %.1f kHz (single core)\n", 1000.0 / std::max(p50, 1e-6));
    return 0;
}
