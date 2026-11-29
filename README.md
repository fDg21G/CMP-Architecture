# Continuous Memory Projection (CMP)

**Zero-Copy Spatial Grounding of Large Language Models via Symplectic Cross-Attention**

[![Paper](https://img.shields.io/badge/Paper-CMP%20v9%20(2026)-b31b1b.svg)](https://github.com/fDg21G/CMP-Architecture)
[![C++17](https://img.shields.io/badge/Systems-C%2B%2B17%20Lock--Free-00599C.svg?logo=c%2B%2B&logoColor=white)](src/tbar_stress.cpp)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch%20%7C%20CUDA-EE4C2C.svg?logo=pytorch&logoColor=white)](src/cmp_architecture.py)
[![MuJoCo](https://img.shields.io/badge/Physics-Yoshida--4%20%7C%20MuJoCo%20v5-2E8B57.svg)](benchmarks/run_frozen_qwen_suite.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official reference implementation for the research paper:
> **Continuous Memory Projection: Zero-Copy Spatial Grounding of Large Language Models via Symplectic Cross-Attention**  
> **Houssam Rharbi** — *CPGE Al Khansaa, Casablanca, Morocco*

---

## Overview

Autoregressive language models typically perceive continuous dynamical systems through discrete text serialization (`state -> string -> tokens -> embeddings`), a bottleneck we term the **Serialization Trap**. Formatting high-frequency physical trajectories (e.g., 60 Hz simulations) into text destroys phase-space metric structure, breaks deterministic integration causality, and introduces serialization latency exceeding the 16.67 ms physics tick.

**Continuous Memory Projection (CMP)** removes discrete text serialization from the physics-to-language interface through three decoupled axes:

```text
+-----------------------+     O(1) Atomic      +-----------------------------+     K << N Slots     +-----------------------------------+
|   Physics Integrator  | -------------------> |   Axis 1: TBAR (C++17)      | -------------------> |   Axis 2: PPE / Equivariant Enc.  |
|   Yoshida-4 (60 Hz)   |   Index Exchange     |   3x 4096B-Aligned Slots    |   Zero-Copy View     |   Local Cayley Sp(2m,R) Coupling  |
|   N bodies, R^{N x 6} |   (0.155 us on T4)   |   SeqLock + FRESH Bit       |                      |   Sparse Top-k QK-Norm Attention  |
+-----------------------+                      +-----------------------------+                      +-----------------------------------+
                                                                                                                      |
                                                                                                                      v  Z_t in R^{K x d}
                                                                                                    +-----------------------------------+
                                                                                                    |   Axis 3: Layer-Wise GQA KV Inj.  |
                                                                                                    |   Key-LN + Value-Gate sigma(eta)  |
                                                                                                    |   Null-RoPE (theta=0) + Masking   |
                                                                                                    +-----------------------------------+
                                                                                                                      |
                                                                                                                      v
                                                                                                    +-----------------------------------+
                                                                                                    |   Frozen LLM Backbone             |
                                                                                                    |   (e.g., Qwen2.5-0.5B, 24L GQA)   |
                                                                                                    +-----------------------------------+

Core Technical Contributions
 * Axis 1 — Triple-Buffered Atomic Ring (TBAR, Section 4): A page-aligned (4096 B), triple-buffered, single-writer/single-reader (SPSC) memory substrate gated on fourth-order Yoshida symplectic commit boundaries, paired with C++17 acq_rel / release SeqLock fences (Lemmas 1–2).
 * Axis 2 — Physical Projection Encoder (PPE, Section 5): Compresses N-body phase space into K \ll N latent slots using a Cayley-parameterized local symplectic coupling matrix M = (I - X)^{-1}(I + X) \in Sp(2m, \mathbb{R}) (Proposition 1) and O(N \cdot k) sparse top-k force-biased attention with QK-normalization on an unnormalized value path. All learned benchmarks use parameter-matched budgets and zero hand-crafted target-correlated features.
 * Axis 3 — Layer-Wise GQA KV-Prefix Injection (Section 6): Projects latent slots directly into each frozen decoder layer's Grouped Query Attention (GQA) Key/Value space (Proposition 2), decoupling routing scale (per-head Key LayerNorm) from value amplitude (cold-start gate \sigma(\eta^{(\ell)})), supporting amortized O(K) live cache refresh and exact pure-text perplexity preservation via slot masking (attention_mask[:, :K] = 0).
Repository Structure
CMP-Architecture/
├── README.md                              # Project documentation & reproduction guide
├── LICENSE                                # MIT License
├── requirements.txt                       # Python dependencies
├── src/
│   ├── tbar_stress.cpp                    # Axis 1: 4096B-aligned TBAR, Alg. 1 & 2, and 10^6 contention test
│   └── cmp_architecture.py                # Yoshida-4, Cayley Sp(2m,R), PPE, EGNN, Axis 3 GQA KV, & Eq. (7)-(11)
└── benchmarks/
    ├── run_systems_and_ablation.py        # Reproduces Tables 4, 6, 7, 8 & Section 9.3 (Symplectic checks)
    └── run_frozen_qwen_suite.py           # Reproduces Tables 5, 9, 10 & Dual-Rate Decode Latency

Quick Start & Reproduction
1. Environment Setup
git clone [https://github.com/fDg21G/CMP-Architecture.git](https://github.com/fDg21G/CMP-Architecture.git)
cd CMP-Architecture
pip install -r requirements.txt

2. Axis 1: Native C++17 Cross-Thread Contention Stress Test (Section 4.6)
Compiles and runs 1{,}000{,}000 contested OS-thread acquisitions at N=4096 (102,400 B = 25 x 4096 B slots) with SeqLock epoch verification:
g++ -O3 -std=c++17 -pthread src/tbar_stress.cpp -o tbar_stress
./tbar_stress

3. Systems Scaling, Fair Transport, Symplectic Check & Leakage-Free Ablation
Reproduces Table 4 (parameter-matched future-state N-body ablation + EGNN + Axis 3), Section 9.3 (Cayley symplectic defect at d=256 and 1000-step float64 Yoshida-4 vs. RK4 energy error), Table 6 (fair transport latency vs. DLPack, CUDA Pinned H2D, Binary, and JSON), Table 7 (N \le 4096 GPU latency & 192\times memory reduction), and Table 8 (O(K) live KV-cache refresh):
python benchmarks/run_systems_and_ablation.py

4. Frozen Qwen2.5-0.5B Grounding, Real MuJoCo v5 & Cache/Language Audits
Reproduces Table 5 (leakage-free future N-body and real MuJoCo Hopper-v5 / Walker2d-v5 under parameter-matched 425K vs. 426K budgets), Table 9 (amortized KV-cache staleness fidelity), Table 10 (text perplexity preservation via slot masking), and Section 9.4 (single-token decode latency):
python benchmarks/run_frozen_qwen_suite.py

Verified Benchmark Summary (NVIDIA Tesla T4)
| Paper Ref. | Benchmark / Experiment | CMP Result | Comparator / Baseline | Key Finding |
|---|---|---|---|---|
| Sec. 4.6 | C++17 Contention (10^6 reads, N=4096) | 0.028 µs mean (p99.9: 0.238 µs) | — | 0 torn reads, 0 SeqLock retries |
| Table 6 | Snapshot Handoff (N=4096, 98,304 B) | 0.155 µs (Device Pointer) | 1.929 µs (DLPack) / 10.776 µs (Pinned H2D) | 12.4× faster than DLPack (1.85e5× vs. JSON) |
| Sec. 9.3 | Cayley Symplectic Defect (d=256, 20 seeds) | 1.67e-6 (\det M \in [0.999991, 1.000015]) | — | Matches float32 round-off (Prop. 1) |
| Sec. 9.3 | 1000-Step Energy Error (float64) | 4.37e-9 (Yoshida-4) | 9.12e-9 (Non-symplectic RK4) | 2.1× lower bounded energy error |
| Table 4 | Leakage-Free Future N-Body (\Delta T=20) | PPE: 0.0250 ID / 0.5941 OOD | w/o Cayley: 0.0325/0.6687; w/o QK-Norm: 0.0327/0.7002 | EGNN + Axis 3: 0.2295 ± 0.1484 OOD |
| Table 5 | Frozen Qwen2.5-0.5B (425K vs. 426K) | 0.0131 (N-body) / 0.0079 (Hopper-v5) / 0.0120 (Walker2d-v5) | Prefix: 0.0208 / 0.0091 / 0.0144 | Lower OOD MSE across all 3 benchmarks |
| Table 7 | Interaction-Graph Memory (N=4096, k=32) | 1.00 MB (O(N \cdot k)) | 192.00 MB (Dense N \times N \times 3) | 192× memory reduction |
| Table 8 | Live KV Refresh (L=4096, 24L GQA) | 4.452 ms (O(K), K=64) | 318.760 ms (O(L^2) Causal Re-Prefill) | 71.6× speedup |
| Table 9 | Cache Staleness Fidelity (L=46, B=64) | 32.81% (KL = 0.1646, 83.24 ms) | Exact: 34.38% (285.94 ms); Stale: 9.38% | 3.43× faster, small fidelity trade-off |
| Table 10 | Pure-Text Perplexity Preservation | 44.62 (attention_mask[:, :K] = 0) | Active: 3690.23; Zeroed V=0: 849.97 | Exact zero-degradation when masked |
| Sec. 9.4 | Dual-Rate Execution Budget (T4) | 60 Hz sync / 30.7 tok/s decode | 32.55 ms/token (B=1 autoregressive) | Decoupled physics & generation rates |
Citation
If you find this architecture or benchmark suite useful in your research, please cite:
@article{rharbi2026cmp,
  title   = {Continuous Memory Projection: Zero-Copy Spatial Grounding of Large Language Models via Symplectic Cross-Attention},
  author  = {Rharbi, Houssam},
  year    = {2026},
  note    = {CPGE Al Khansaa, Morocco. Code: [https://github.com/fDg21G/CMP-Architecture](https://github.com/fDg21G/CMP-Architecture)}
}

Acknowledgments & Dedication
The author thanks the open-source community for the foundational software tools used in this research.
Dedicated to Marwa—the captain: I have not forgotten; the architecture applies everything you taught me, and the march continues for you.

---
