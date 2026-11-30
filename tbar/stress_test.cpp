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
constexpr std::size_t kFullAuditReads = 50'000;
constexpr std::size_t kLatencyReads = 1'000'000;
using Clock = std::chrono::steady_clock;

}  // namespace

int main() {
    auto ring = std::make_unique<cmp::TBAR<kBodies>>();
    constexpr std::size_t kFloats = cmp::BufferSlot<kBodies>::kStateFloats;

    for (std::size_t i = 0; i < 3; ++i) {
        const auto addr = reinterpret_cast<std::uintptr_t>(&ring->slot_at(i));
        if (addr % cmp::kPageSize != 0) {
            std::fprintf(stderr, "slot %zu not 4096 B aligned\n", i);
            return 1;
        }
    }

    // --- Pass 1: Full-payload torn-read audit (every one of the 24,576 floats) ---
    std::atomic<bool> stop_audit{false};
    std::atomic<std::uint64_t> audit_published{0};

    std::thread audit_writer([&]() {
        std::vector<float> buf(kFloats);
        std::uint64_t fid = 1;
        while (!stop_audit.load(std::memory_order_relaxed)) {
            const float tag = static_cast<float>(fid & 0xFFFFu);
            std::fill(buf.begin(), buf.end(), tag);
            ring->commit(buf.data(), fid);
            audit_published.store(fid, std::memory_order_relaxed);
            ++fid;
        }
    });

    while (audit_published.load(std::memory_order_acquire) == 0) {
        std::this_thread::yield();
    }

    std::uint64_t torn_words = 0;
    std::uint64_t torn_frames = 0;
    std::uint64_t retries = 0;
    std::uint64_t non_mono = 0;
    std::uint64_t last_fid = 0;
    std::uint64_t distinct_frames = 0;

    for (std::size_t i = 0; i < kFullAuditReads; ++i) {
        const auto* slot = ring->acquire();
        const std::uint64_t e0 = slot->epoch.load(std::memory_order_acquire);
        const std::uint64_t fid = slot->frame_id;

        if (fid < last_fid) ++non_mono;
        if (fid > last_fid) ++distinct_frames;
        last_fid = fid;

        if (fid > 0) {
            const float expected = static_cast<float>(fid & 0xFFFFu);
            bool frame_bad = false;
            for (std::size_t j = 0; j < kFloats; ++j) {
                if (slot->data[j] != expected) {
                    ++torn_words;
                    frame_bad = true;
                }
            }
            if (frame_bad) ++torn_frames;
        }

        const std::uint64_t e1 = slot->epoch.load(std::memory_order_acquire);
        if ((e0 & 1u) || e0 != e1) ++retries;
    }

    stop_audit.store(true, std::memory_order_relaxed);
    audit_writer.join();

    // --- Pass 2: Pure wait-free acquire() handoff latency under live writer ---
    std::atomic<bool> stop_lat{false};
    std::atomic<std::uint64_t> lat_published{0};

    std::thread lat_writer([&]() {
        std::vector<float> buf(kFloats, 1.0f);
        std::uint64_t fid = 1;
        while (!stop_lat.load(std::memory_order_relaxed)) {
            buf[0] = static_cast<float>(fid & 0xFFFFu);
            ring->commit(buf.data(), fid);
            lat_published.store(fid, std::memory_order_relaxed);
            ++fid;
        }
    });

    while (lat_published.load(std::memory_order_acquire) == 0) {
        std::this_thread::yield();
    }

    std::vector<double> lat_us(kLatencyReads);
    for (std::size_t i = 0; i < kLatencyReads; ++i) {
        const auto t0 = Clock::now();
        const auto* slot = ring->acquire();
        const auto t1 = Clock::now();
        (void)slot;
        lat_us[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }

    stop_lat.store(true, std::memory_order_relaxed);
    lat_writer.join();

    double sum = 0.0;
    for (double x : lat_us) sum += x;
    std::sort(lat_us.begin(), lat_us.end());
    auto pct = [&](double p) {
        return lat_us[static_cast<std::size_t>(p * (kLatencyReads - 1))];
    };

    std::printf("[Pass 1 | Full Payload Audit] slot_bytes=%zu  floats_per_read=%zu  reads=%zu  "
                "writer_frames=%llu  distinct_seen=%llu\n",
                sizeof(cmp::BufferSlot<kBodies>), kFloats, kFullAuditReads,
                static_cast<unsigned long long>(audit_published.load()),
                static_cast<unsigned long long>(distinct_frames));
    std::printf("  errors: torn_frames=%llu  torn_words=%llu  seqlock_retries=%llu  monotonicity=%llu\n",
                static_cast<unsigned long long>(torn_frames),
                static_cast<unsigned long long>(torn_words),
                static_cast<unsigned long long>(retries),
                static_cast<unsigned long long>(non_mono));
    std::printf("[Pass 2 | Handoff Latency]    reads=%zu  writer_frames=%llu\n",
                kLatencyReads, static_cast<unsigned long long>(lat_published.load()));
    std::printf("  latency_us: mean=%.4f  p50=%.4f  p99=%.4f  p99.9=%.4f\n",
                sum / static_cast<double>(kLatencyReads),
                pct(0.50), pct(0.99), pct(0.999));

    return (torn_frames || torn_words || retries || non_mono) ? 2 : 0;
}
