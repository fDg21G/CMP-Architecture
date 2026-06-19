// ─── shared_physics_bus.h ───────────────────────────────────────
// AXIS 3: Lock-Free Triple-Buffered Atomic Ring (TBAR)
// Compiled to WASM, runs in the same linear memory as the C++ engine.

#pragma once
#include <atomic>
#include <cstdint>
#include <cstring>

// ── Constants ────────────────────────────────────────────────────
static constexpr int    MAX_BODIES    = 4096;
static constexpr int    STATE_FLOATS  = MAX_BODIES * 6; // [qx,qy,qz,px,py,pz]
static constexpr int    NUM_BUFFERS   = 3;

// ── Per-buffer metadata (lives in the first cache line) ──────────
struct alignas(64) BufferMeta {
    std::atomic<uint64_t> epoch;        // Even = committed, Odd = in-progress
    uint64_t              frame_number; // Monotonic physics frame counter
    float                 sim_time;     // Simulation time at commit
    float                 total_energy; // H(q,p) for consistency checks
    uint8_t               _pad[64 - sizeof(uint64_t)*2 - sizeof(float)*2];
};
static_assert(sizeof(BufferMeta) == 64, "BufferMeta must be exactly one cache line");

// ── The Fix: Page Aligned Buffer ─────────────────────────────────
// Ensures Zero-Copy WebGPU / TensorRT external memory compatibility.
struct alignas(4096) PageAlignedBuffer {
    float data[STATE_FLOATS];
};

// ── The Bus (statically allocated, WASM linear memory section) ───
struct alignas(64) PhysicsBus {
    alignas(64) std::atomic<int32_t> write_idx;  // Physics owns this buffer
    alignas(64) std::atomic<int32_t> ready_idx;  // Last RK4-committed buffer
    alignas(64) std::atomic<int32_t> read_idx;   // AI currently reading this

    BufferMeta meta[NUM_BUFFERS];
    PageAlignedBuffer state[NUM_BUFFERS];

    // ── Writer API (called by C++ physics engine) ─────────────────
    inline void rk4_begin(uint64_t frame, float t) {
        int w = write_idx.load(std::memory_order_relaxed);
        meta[w].epoch.store(meta[w].epoch.load(std::memory_order_relaxed) | 1ULL, std::memory_order_release);
        meta[w].frame_number = frame;
        meta[w].sim_time     = t;
    }

    inline void rk4_commit(float* final_state, int n_bodies, float energy) {
        int w = write_idx.load(std::memory_order_relaxed);
        std::memcpy(state[w].data, final_state, n_bodies * 6 * sizeof(float));
        meta[w].total_energy = energy;

        uint64_t old_epoch = meta[w].epoch.load(std::memory_order_relaxed);
        meta[w].epoch.store(old_epoch + 1, std::memory_order_release);

        int32_t prev_ready = ready_idx.exchange(w, std::memory_order_acq_rel);
        write_idx.store(prev_ready, std::memory_order_relaxed);
    }

    // ── Reader API (called by AI inference / WASM→JS bridge) ──────
    inline const float* acquire_snapshot(BufferMeta* out_meta) {
        int32_t current_read = read_idx.load(std::memory_order_relaxed);
        int32_t fresh = ready_idx.exchange(current_read, std::memory_order_acq_rel);

        if (fresh != current_read) {
            read_idx.store(fresh, std::memory_order_relaxed);
            current_read = fresh;
        }

        uint64_t ep = meta[current_read].epoch.load(std::memory_order_acquire);
        if (ep & 1ULL) return nullptr; // Should be unreachable under correct usage

        if (out_meta) *out_meta = meta[current_read];
        return state[current_read].data;
    }
};

extern "C" PhysicsBus* get_physics_bus();