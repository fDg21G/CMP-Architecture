# Continuous Memory Projection (CMP)

**Zero-Copy Spatial Grounding of Large Language Models via Symplectic Cross-Attention**

[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b?style=flat-square)](CMP_Research_Paper.pdf)
[![C++17](https://img.shields.io/badge/Systems-C%2B%2B17-00599C?style=flat-square)](src/tbar_stress.cpp)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?style=flat-square)](src/cmp_architecture.py)
[![MuJoCo](https://img.shields.io/badge/Physics-MuJoCo%20v5-2E8B57?style=flat-square)](benchmarks/run_frozen_qwen_suite.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-4c1?style=flat-square)](LICENSE)

Official C++17 and PyTorch reference implementation for:

> **Continuous Memory Projection: Zero-Copy Spatial Grounding of Large Language Models via Symplectic Cross-Attention**  
> Houssam Rharbi — *CPGE Al Khansaa, Morocco*

---

## Overview

Grounding autoregressive language models in high-frequency continuous simulations (e.g., 60 Hz dynamical systems) via text serialization (`state -> string -> tokens -> embeddings`) introduces three coupled bottlenecks—the **Serialization Trap**: loss of phase-space metric structure, loss of integration causality, and serialization latency exceeding a 16.67 ms physics tick.

**Continuous Memory Projection (CMP)** replaces text serialization with a three-axis data-flow pipeline:

$$S_t \xrightarrow{\text{TBAR (Axis 1)}} \hat{S}_t \xrightarrow{\Phi\text{ (Axis 2, PPE)}} Z_t \in \mathbb{R}^{K \times d} \xrightarrow{\text{Layer-Wise GQA KV (Axis 3)}} \text{Frozen LLM}$$

- **Axis 1 — Triple-Buffered Atomic Ring (`TBAR`):** A 4096-byte page-aligned, single-writer/single-reader (SPSC) atomic ring gated on fourth-order Yoshida commit boundaries, providing reader-side zero-copy acquisition via an atomic index exchange with C++17 SeqLock fences (Lemmas 1–2).
- **Axis 2 — Physical Projection Encoder (`PPE`):** Compresses $N$-body phase space into $K \ll N$ latent slots via a Cayley-parameterized local symplectic coupling matrix $M = (I - X)^{-1}(I + X) \in Sp(2m, \mathbb{R})$ (Proposition 1) and $O(N \cdot k)$ sparse top-$k$ force-biased attention with QK-normalization on an unnormalized value path. No hand-crafted target-correlated global statistics are supplied.
- **Axis 3 — Layer-Wise GQA KV-Prefix Injection:** Projects $Z_t$ independently into each frozen decoder layer's Grouped Query Attention (GQA) Key/Value space (Proposition 2) using per-head Key LayerNorm, cold-start value gating $\sigma(\eta^{(\ell)})$, Null-RoPE ($\theta = 0$), amortized $O(K)$ mid-generation KV-cache refresh, and exact text-turn slot masking (`attention_mask[:, :K] = 0`).

---

## Repository Structure

```text
CMP-Architecture/
├── CMP_Research_Paper.pdf                 # Full manuscript (19 pages)
├── README.md                              # Documentation and reproduction guide
├── LICENSE                                # MIT License
├── .gitignore                             # Build and cache exclusions
├── requirements.txt                       # Python dependencies
├── src/
│   ├── __init__.py                        # Package exports
│   ├── tbar_stress.cpp                    # Axis 1: 4096 B TBAR, Algorithms 1–2, 10^6 contention test
│   └── cmp_architecture.py                # Yoshida-4, Cayley Sp(2m,R), PPE, EGNN, Axis 3 GQA KV, Loss
└── benchmarks/
    ├── run_systems_and_ablation.py        # Tables 4, 6, 7, 8 and Section 9.3
    └── run_frozen_qwen_suite.py           # Tables 5, 9, 10 and dual-rate decode latency
```

---

## Paper-to-Code Mapping

| Paper Section / Table | Experiment | Implementation |
| :--- | :--- | :--- |
| Section 4.6 | Native C++17 cross-thread OS contention ($10^6$ acquisitions, $N=4096$) | `src/tbar_stress.cpp` |
| Section 9.3, Figure 4 | Cayley symplectic defect ($d=256$) & 1000-step `float64` Yoshida-4 vs. RK4 | `benchmarks/run_systems_and_ablation.py` |
| Table 4, Figure 2 | Leakage-free future-state $N$-body ablation ($\Delta T=20$) & `EGNN + Axis 3` | `benchmarks/run_systems_and_ablation.py` |
| Table 5, Figure 3 | Frozen `Qwen2.5-0.5B` grounding on $N$-body, `Hopper-v5`, and `Walker2d-v5` | `benchmarks/run_frozen_qwen_suite.py` |
| Table 6, Figure 5a | Fair snapshot handoff latency at $N=4096$ (TBAR vs. DLPack, H2D, Binary, JSON) | `benchmarks/run_systems_and_ablation.py` |
| Table 7, Figure 5b–c | GPU Sparse PPE + Decoder KV latency & $192\times$ interaction-graph memory scaling | `benchmarks/run_systems_and_ablation.py` |
| Table 8 | Live $O(K)$ KV-cache refresh vs. $O(L^2)$ causal re-prefill ($L \in \{512..4096\}$) | `benchmarks/run_systems_and_ablation.py` |
| Table 9 | Mid-generation KV-cache staleness fidelity ($L=46, B=64, K=8$) | `benchmarks/run_frozen_qwen_suite.py` |
| Table 10 & Sec. 9.4 | Pure-text perplexity preservation & single-token decode latency (`B=1`) | `benchmarks/run_frozen_qwen_suite.py` |

---

## Installation and Reproduction

Tested on an **NVIDIA Tesla T4** GPU (CUDA 13.0, PyTorch 2.11, GCC with C++17).

```bash
git clone [https://github.com/fDg21G/CMP-Architecture.git](https://github.com/fDg21G/CMP-Architecture.git)
cd CMP-Architecture
pip install -r requirements.txt
```

### 1. Axis 1: C++17 Cross-Thread Contention Audit (Section 4.6)

```bash
g++ -O3 -std=c++17 -pthread src/tbar_stress.cpp -o tbar_stress
./tbar_stress
```

### 2. Symplectic Checks, Fair Transport, Scaling & Ablation (Tables 4, 6, 7, 8)

```bash
python benchmarks/run_systems_and_ablation.py
```

### 3. Frozen `Qwen2.5-0.5B`, MuJoCo `v5`, Cache Staleness & Language Preservation (Tables 5, 9, 10)

```bash
python benchmarks/run_frozen_qwen_suite.py
```

---

## Summary of Results (NVIDIA Tesla T4)

### Systems & Symplectic Verification

| Metric | CMP | Comparator / Reference | Notes |
| :--- | :---: | :---: | :--- |
| C++17 OS Contention ($N=4096$, $10^6$ reads) | `0.028 µs` mean | `p50: 0.025 µs`, `p99.9: 0.238 µs` | `0` torn reads, `0` retries, `0` monotonicity violations |
| GPU Snapshot Handoff ($N=4096$, `98,304 B`) | `0.155 µs` | `1.929 µs` (DLPack) / `10.776 µs` (Pinned H2D) | `12.4×` faster than DLPack; `437.5×` vs. Binary+H2D; `28.7 ms` JSON |
| Interaction-Graph Memory ($N=4096, k=32$) | `1.00 MB` | `192.00 MB` (Dense $N \times N \times 3$) | `192×` memory reduction |
| Cayley Symplectic Defect ($d=256$, 20 seeds) | `1.67e-6` | $\det M \in [0.999991, 1.000015]$ | Consistent with `float32` round-off |
| 1000-Step Energy Error (`float64`) | `4.37e-9` (Yoshida-4) | `9.12e-9` (RK4) | `2.1×` lower bounded relative energy error |
| Live KV-Cache Refresh ($L=4096$, 24L GQA) | `4.452 ms` ($O(K)$) | `318.760 ms` ($O(L^2)$ Re-Prefill) | `71.6×` speedup (`B=1, K=64`) |
| Cache Staleness Fidelity ($L=46, B=64, K=8$) | `32.81%` (`83.24 ms`) | `34.38%` (`285.94 ms`, Exact) / `9.38%` (Stale) | `3.43×` speedup, `KL = 0.1646` |
| Pure-Text Perplexity Preservation | `44.62` (Masked) | `3690.23` (Active) / `849.97` ($V=0$) | Exact recovery via `attention_mask[:, :K] = 0` |
| Autoregressive Decode Latency (`Qwen2.5-0.5B`) | `32.55 ms/tok` | `30.7 tokens/s` (`B=1`) | Dual-rate: 60 Hz sync decoupled from generation |

### Leakage-Free Future-State Prediction (Table 4, $\Delta T = 20$ steps, 5 Seeds)

| Variant | Parameters | ID MSE $\downarrow$ | OOD MSE $\downarrow$ |
| :--- | :---: | :---: | :---: |
| CMP (full) | 161,861 | **`0.0250 ± 0.0027`** | `0.5941 ± 0.0668` |
| CMP without Cayley coupling | 161,861 | `0.0325 ± 0.0079` | `0.6687 ± 0.1244` |
| CMP without QK-Norm | 161,861 | `0.0327 ± 0.0078` | `0.7002 ± 0.0607` |
| **EGNN + Axis 3 (KV)** | 159,748 | `0.0315 ± 0.0114` | **`0.2295 ± 0.1484`** |

### Frozen `Qwen2.5-0.5B` Grounding (Table 5, Parameter-Matched: 425K vs. 426K)

| Benchmark | OOD Metric | CMP (425K) | Prefix (426K) | Relative Change |
| :--- | :--- | :---: | :---: | :---: |
| $N$-Body, future state | MSE $\downarrow$ | **`0.0131`** | `0.0208` | `37.0%` lower |
| $N$-Body, future state | Strict Accuracy (%) $\uparrow$ | **`27.29 ± 5.91`** | `24.17 ± 4.74` | `+3.12 pp` |
| MuJoCo `Hopper-v5` | MSE $\downarrow$ | **`0.0079`** | `0.0091` | `13.2%` lower |
| MuJoCo `Walker2d-v5` | MSE $\downarrow$ | **`0.0120`** | `0.0144` | `16.7%` lower |

---

## Implementation Notes

- **Scope of guarantees:** Symplectic membership ($M \in Sp(2m, \mathbb{R})$) holds locally for the Cayley coupling layer rather than the full encoder. TBAR is reader-side zero-copy and targets an SPSC topology.
- **Hugging Face `DynamicCache`:** The frozen `Qwen2.5-0.5B` benchmarks in `benchmarks/run_frozen_qwen_suite.py` store physical keys ($\theta = 0$) in standard `DynamicCache` without modifying internal model kernels; text queries therefore remain RoPE-rotated when attending to `past_key_values` (see Section 9.2).
- **Text-only turns:** Setting physical values to zero ($V = 0$) does not restore base text perplexity because physical keys retain softmax mass; exact zero-degradation requires masking the $K$ physical prefix positions via `attention_mask[:, :K] = 0`.

---

## Citation

```bibtex
@misc{rharbi2026cmp,
  title  = {Continuous Memory Projection: Zero-Copy Spatial Grounding of Large Language Models via Symplectic Cross-Attention},
  author = {Rharbi, Houssam},
  year   = {2026},
  note   = {CPGE Al Khansaa, Morocco. Code: [https://github.com/fDg21G/CMP-Architecture](https://github.com/fDg21G/CMP-Architecture)}
}
```

## License

Released under the [MIT License](LICENSE).
