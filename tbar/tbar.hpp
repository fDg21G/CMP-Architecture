#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace cmp {

inline constexpr std::size_t kPageSize = 4096;

template <std::size_t NumBodies>
struct alignas(kPageSize) BufferSlot {
    static constexpr std::size_t kStateFloats = NumBodies * 6;
    static constexpr std::size_t kStateBytes = kStateFloats * sizeof(float);

    std::atomic<std::uint64_t> epoch{0};
    std::uint64_t frame_id{0};
    float data[kStateFloats]{};
};

// SPSC triple-buffered atomic ring. Reader acquire() is wait-free O(1).
template <std::size_t NumBodies>
class TBAR {
public:
    using Slot = BufferSlot<NumBodies>;

    static_assert(sizeof(Slot) % kPageSize == 0,
                  "BufferSlot size must be a multiple of 4096 B.");
    static_assert(alignof(Slot) == kPageSize,
                  "BufferSlot must be 4096 B aligned for zero-copy GPU import.");

    TBAR() noexcept : write_idx_(0), ready_(1), read_idx_(2) {}

    TBAR(const TBAR&) = delete;
    TBAR& operator=(const TBAR&) = delete;

    // Publish a completed Yoshida-4 snapshot into the writer-owned slot.
    void commit(const float* src, std::uint64_t frame_id) noexcept {
        const std::uint32_t w = write_idx_.load(std::memory_order_relaxed);
        Slot& slot = slots_[w];

        // Odd epoch while writing (SeqLock defense in depth).
        slot.epoch.fetch_add(1, std::memory_order_acq_rel);
        std::atomic_thread_fence(std::memory_order_release);

        slot.frame_id = frame_id;
        std::memcpy(slot.data, src, Slot::kStateBytes);

        std::atomic_thread_fence(std::memory_order_release);
        slot.epoch.fetch_add(1, std::memory_order_release);

        const std::uint32_t prev =
            ready_.exchange(w | kFreshBit, std::memory_order_acq_rel);
        write_idx_.store(prev & kIdxMask, std::memory_order_relaxed);
    }

    // Wait-free reader handoff; returned pointer stays owned until next acquire().
    const Slot* acquire() noexcept {
        std::uint32_t r = read_idx_.load(std::memory_order_relaxed);
        const std::uint32_t rw = ready_.load(std::memory_order_acquire);

        if (rw & kFreshBit) {
            const std::uint32_t old = ready_.exchange(r, std::memory_order_acq_rel);
            r = old & kIdxMask;
            read_idx_.store(r, std::memory_order_relaxed);
        }
        return &slots_[r];
    }

    const Slot& slot_at(std::size_t idx) const noexcept { return slots_[idx]; }

private:
    static constexpr std::uint32_t kFreshBit = 0x80000000u;
    static constexpr std::uint32_t kIdxMask = 0x3u;

    Slot slots_[3];
    alignas(64) std::atomic<std::uint32_t> write_idx_;
    alignas(64) std::atomic<std::uint32_t> ready_;
    alignas(64) std::atomic<std::uint32_t> read_idx_;
};

}  // namespace cmp
