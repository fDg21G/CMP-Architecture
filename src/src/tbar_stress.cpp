// =============================================================================
// src/tbar_stress.cpp
// Axis 1: Triple-Buffered Atomic Ring (TBAR)
//   - Page-aligned (4096 B) BufferSlot with 16 B header (Section 4.1)
//   - Algorithm 1: Wait-Free Writer Commit with C++17 SeqLock fences (Boehm 2012)
//   - Algorithm 2: Wait-Free Reader Snapshot Acquisition with FRESH bit
//   - Section 4.6: 1,000,000 contested OS-thread acquisitions at N = 4096
// =============================================================================
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <thread>
#include <vector>

constexpr size_t PAGE_SIZE    = 4096;
constexpr size_t N_BODIES     = 4096;
constexpr size_t STATE_BYTES  = N_BODIES * 6 * sizeof(float);  // 98,304 B
constexpr size_t HEADER_BYTES = 2 * sizeof(uint64_t);          // 16 B (epoch + frame_id)
constexpr size_t RAW_BYTES    = HEADER_BYTES + STATE_BYTES;    // 98,320 B
constexpr size_t SLOT_BYTES   = ((RAW_BYTES + PAGE_SIZE - 1) / PAGE_SIZE) * PAGE_SIZE; // 102,400 B (25 pages)
constexpr size_t PAD_BYTES    = SLOT_BYTES - RAW_BYTES;

constexpr uint32_t FRESH_BIT  = 0x80000000u;
constexpr uint32_t IDX_MASK   = 0x7FFFFFFFu;

struct alignas(PAGE_SIZE) BufferSlot {
    std::atomic<uint64_t> epoch{0};
    uint64_t frame_id{0};
    float data[STATE_BYTES / sizeof(float)];
    uint8_t pad[PAD_BYTES];
};

static_assert(sizeof(BufferSlot) == 102400, "For N=4096, BufferSlot must be 25 x 4096 B = 102,400 B");
static_assert(sizeof(BufferSlot) % PAGE_SIZE == 0, "BufferSlot must be an exact multiple of PAGE_SIZE");

struct TBARRing {
    BufferSlot slots[3];
    std::atomic<uint32_t> write_idx{0};
    std::atomic<uint32_t> ready_idx{1};
    std::atomic<uint32_t> read_idx{2};

    // Algorithm 1: Wait-Free Writer Commit (post-Yoshida-4 composition)
    inline void commit_snapshot(const float* s_final, uint64_t f_id) noexcept {
        uint32_t w = write_idx.load(std::memory_order_relaxed);
        slots[w].epoch.fetch_add(1, std::memory_order_acq_rel);   // even -> odd (SeqLock)
        std::atomic_thread_fence(std::memory_order_release);      // odd epoch precedes payload
        slots[w].frame_id = f_id;
        std::memcpy(slots[w].data, s_final, STATE_BYTES);         // single bulk write
        std::atomic_thread_fence(std::memory_order_release);      // payload precedes even epoch
        slots[w].epoch.fetch_add(1, std::memory_order_release);   // odd -> even
        uint32_t prev = ready_idx.exchange(w | FRESH_BIT, std::memory_order_acq_rel);
        write_idx.store(prev & IDX_MASK, std::memory_order_relaxed);
    }

    // Algorithm 2: Wait-Free Reader Snapshot Acquisition (reader-side zero-copy)
    inline const BufferSlot* acquire_snapshot() noexcept {
        uint32_t r  = read_idx.load(std::memory_order_relaxed);
        uint32_t rw = ready_idx.load(std::memory_order_acquire);
        if (rw & FRESH_BIT) {
            uint32_t old = ready_idx.exchange(r, std::memory_order_acq_rel);
            r = old & IDX_MASK;
            read_idx.store(r, std::memory_order_relaxed);
        }
        return &slots[r];
    }
};

TBARRing g_ring;
std::atomic<bool> g_stop{false};

int main() {
    const int NUM_READS = 1000000;
    std::vector<double> latencies_ns(NUM_READS);
    uint64_t seqlock_retries = 0;
    uint64_t torn_reads = 0;
    uint64_t monotonicity_violations = 0;

    std::thread writer([&]() {
        std::vector<float> s_final(N_BODIES * 6, 1.0f);
        uint64_t f_id = 1;
        while (!g_stop.load(std::memory_order_relaxed)) {
            s_final[0] = static_cast<float>(f_id);
            s_final[N_BODIES * 6 - 1] = static_cast<float>(f_id);
            g_ring.commit_snapshot(s_final.data(), f_id);
            ++f_id;
        }
    });

    uint64_t last_frame = 0;
    for (int i = 0; i < NUM_READS; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        const BufferSlot* slot = g_ring.acquire_snapshot();
        uint64_t e1   = slot->epoch.load(std::memory_order_acquire);
        uint64_t curf = slot->frame_id;
        float v_first = slot->data[0];
        float v_last  = slot->data[N_BODIES * 6 - 1];
        uint64_t e2   = slot->epoch.load(std::memory_order_acquire);
        auto t1 = std::chrono::steady_clock::now();

        latencies_ns[i] = std::chrono::duration<double, std::nano>(t1 - t0).count();
        if (e1 != e2 || (e1 & 1ULL)) ++seqlock_retries;
        if (v_first != v_last)       ++torn_reads;
        if (curf < last_frame)       ++monotonicity_violations;
        last_frame = curf;
    }

    g_stop.store(true, std::memory_order_relaxed);
    writer.join();

    std::sort(latencies_ns.begin(), latencies_ns.end());
    double mean_us = 0.0;
    for (double x : latencies_ns) mean_us += x;
    mean_us = (mean_us / NUM_READS) / 1000.0;
    double p50_us  = latencies_ns[NUM_READS * 50  / 100]  / 1000.0;
    double p99_us  = latencies_ns[NUM_READS * 99  / 100]  / 1000.0;
    double p999_us = latencies_ns[NUM_READS * 999 / 1000] / 1000.0;

    std::cout << "=== TBAR Cross-Thread Contention Stress Test (1,000,000 Acquisitions, N=4096) ===\n";
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "  sizeof(BufferSlot): " << sizeof(BufferSlot) << " B ("
              << sizeof(BufferSlot) / PAGE_SIZE << " x " << PAGE_SIZE << " B pages)\n";
    std::cout << "  Contention Latency -> Mean: " << mean_us << " us | p50: " << p50_us
              << " us | p99: " << p99_us << " us | p99.9: " << p999_us << " us\n";
    std::cout << "  Torn Reads: " << torn_reads << " / " << NUM_READS
              << " | SeqLock Retries: " << seqlock_retries << " / " << NUM_READS
              << " | Monotonicity Violations (Lemma 2): " << monotonicity_violations << "\n";
    return 0;
}

