#include "tbar.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <thread>
#include <vector>

namespace {

constexpr std::size_t kBodies = 4096;
constexpr std::size_t kAcquisitions = 1'000'000;
using Clock = std::chrono::steady_clock;

}  // namespace

int main() {
    auto ring = std::make_unique<cmp::TBAR<kBodies>>();

    for (std::size_t i = 0; i < 3; ++i) {
        const auto addr = reinterpret_cast<std::uintptr_t>(&ring->slot_at(i));
        if (addr % cmp::kPageSize != 0) {
            std::fprintf(stderr, "slot %zu not page-aligned\n", i);
            return 1;
        }
    }

    std::atomic<bool> stop{false};
    std::atomic<std::uint64_t> published{0};

    std::thread writer([&]() {
        std::vector<float> buf(cmp::BufferSlot<kBodies>::kStateFloats, 0.0f);
        std::uint64_t fid = 1;
        while (!stop.load(std::memory_order_relaxed)) {
            const float tag = static_cast<float>(fid & 0xFFFFu);
            buf[0] = tag;
            buf[buf.size() / 2] = tag + 1.0f;
            buf.back() = tag + 2.0f;

            ring->commit(buf.data(), fid);
            published.store(fid, std::memory_order_relaxed);
            ++fid;
        }
    });

    while (published.load(std::memory_order_acquire) == 0) {
        std::this_thread::yield();
    }

    std::vector<double> lat_us(kAcquisitions);
    std::uint64_t last_fid = 0;
    std::uint64_t torn = 0;
    std::uint64_t retries = 0;
    std::uint64_t non_mono = 0;

    constexpr std::size_t kMid = cmp::BufferSlot<kBodies>::kStateFloats / 2;
    constexpr std::size_t kEnd = cmp::BufferSlot<kBodies>::kStateFloats - 1;

    for (std::size_t i = 0; i < kAcquisitions; ++i) {
        const auto t0 = Clock::now();
        const auto* slot = ring->acquire();
        const auto t1 = Clock::now();
        lat_us[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();

        const std::uint64_t e0 = slot->epoch.load(std::memory_order_acquire);
        const std::uint64_t fid = slot->frame_id;
        const float v0 = slot->data[0];
        const float vm = slot->data[kMid];
        const float ve = slot->data[kEnd];
        const std::uint64_t e1 = slot->epoch.load(std::memory_order_acquire);

        if ((e0 & 1u) || e0 != e1) ++retries;
        if (fid < last_fid) ++non_mono;
        last_fid = fid;

        if (fid > 0) {
            const float exp = static_cast<float>(fid & 0xFFFFu);
            if (v0 != exp || vm != exp + 1.0f || ve != exp + 2.0f) ++torn;
        }
    }

    stop.store(true, std::memory_order_relaxed);
    writer.join();

    double sum = 0.0;
    for (double x : lat_us) sum += x;
    std::sort(lat_us.begin(), lat_us.end());
    auto pct = [&](double p) {
        return lat_us[static_cast<std::size_t>(p * (kAcquisitions - 1))];
    };

    std::printf("slot_bytes=%zu  reads=%zu  published=%llu\n",
                sizeof(cmp::BufferSlot<kBodies>), kAcquisitions,
                static_cast<unsigned long long>(published.load()));
    std::printf("latency_us: mean=%.4f  p50=%.4f  p99=%.4f  p99.9=%.4f\n",
                sum / static_cast<double>(kAcquisitions),
                pct(0.50), pct(0.99), pct(0.999));
    std::printf("errors: torn=%llu  seqlock_retries=%llu  monotonicity=%llu\n",
                static_cast<unsigned long long>(torn),
                static_cast<unsigned long long>(retries),
                static_cast<unsigned long long>(non_mono));

    return (torn || retries || non_mono) ? 2 : 0;
}
