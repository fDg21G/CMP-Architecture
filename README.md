<div align="center">

# Continuous Memory Projection (CMP)

### Depth-Selective Logit-Routed KV Grounding for Frozen Language Models

**Houssam Rharbi**  
*CPGE Al Khansaa, Casablanca, Morocco*

[![Paper](https://img.shields.io/badge/Paper-CMP--Architecture.pdf-000000?style=flat-square)](CMP-Architecture.pdf)
[![Status](https://img.shields.io/badge/Neural%20Networks-Submitted-1A1A1A?style=flat-square)](CMP-Architecture.pdf)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0007--3327--8016-333333?style=flat-square)](https://orcid.org/0009-0007-3327-8016)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-4D4D4D?style=flat-square)](requirements.txt)
[![C++17](https://img.shields.io/badge/TBAR-C%2B%2B17-666666?style=flat-square)](tbar/tbar.hpp)
[![License: MIT](https://img.shields.io/badge/License-MIT-777777?style=flat-square)](LICENSE)

[Overview](#overview) • [Live Showcase](#live-closed-loop-showcase-post-submission-extension) • [Key Findings](#key-scientific-findings) • [Benchmarks](#empirical-summary-nvidia-a100-sxm4-40gb) • [Reproducibility](#reproducibility) • [Citation](#citation)

</div>

---

## At a Glance

| Axis | Core Mechanism | Headline Result (A100-SXM4-40GB) |
| :--- | :--- | :--- |
| **Axis 1 — Systems (`TBAR`)** | Wait-free C++17 SPSC page-aligned triple ring | **`0.0328 µs`** mean handoff · **`0`** torn reads (`24,576` floats/slot) |
| **Axis 2 — Geometry (`SE-PPE`)** | Multi-head QK-Norm over $O(N \log N)$ Morton graph | **`3.6×`** lower OOD MSE vs. Sparse EGNN (`2.50e-16` `float64` $E(3)$ invariance) |
| **Axis 3 — Routing (`LRP-KV`)** | Token-adaptive logit shift + late-layer (`L14–27`) KV | **`-48.8%`** params/KV · **`96.5%`** PPL recovery · **`2,592×`** peak gate selectivity |
| **Real-Time Budget** | Asynchronous dual-rate `Phys2KV` refresh | **`14.81 ms`** (≤ 60 Hz) up to **`N = 8,192`** bodies on `Qwen2.5-7B` |

---

## Overview

Autoregressive language models perceive continuous dynamical systems through a single, lossy channel: tokenization. Flattening a 60 Hz $N$-body phase space $S_t \in \mathbb{R}^{N \times 6}$ into discrete text destroys Euclidean metric topology, breaks numerical causality, and enforces serial latency—a failure mode we term the **Serialization Trap**.

**Continuous Memory Projection (CMP)** removes serialization from the physics-to-language path without modifying the tokenizer, embedding table, or frozen transformer weights. The central contribution of this work is **Logit-Routed Partitioned Attention (`LRP-KV`)** and the **Depth-Selective Late-Layer Grounding** it reveals, paired with a sparse $E(3)$-invariant multi-head encoder (`SE-PPE`) over a GPU $O(N \log N)$ Morton Z-order force graph and a wait-free C++17 triple-buffered atomic ring (`TBAR`).

```text
  Yoshida-4 (60 Hz)     Axis 1 (App. A)          Axis 2 (Sec. 4)                     Axis 3 (Sec. 5–6)
 ┌─────────────────┐   ┌────────────────┐   ┌────────────────────────┐   ┌────────────────────────────────────┐   ┌────────────────┐
 │  Phase Space    │──▶│  TBAR (C++17)  │──▶│  O(N log N) Morton     │──▶│  Per-Layer GQA KV Projectors       │──▶│  Frozen LLM    │
 │  S_t ∈ R^(N×6)  │   │  B0, B1, B2    │   │  + Multi-Head SE-PPE   │   │  Injected at ℓ ∈ L_phys            │   │  (Pre-RoPE Q)  │
 └─────────────────┘   │  0.0328 µs     │   │  → Z_t ∈ R^(K×d)       │   │  (All layers, or Late ℓ ≥ Λ/2)     │   └────────────────┘
                       └────────────────┘   └────────────────────────┘   └─────────────────▲──────────────────┘
                                                                                           │
                                                                         ┌─────────────────┴──────────────────┐
                                                                         │  LRP-KV Router: +log ρ_i^(ℓ)       │
                                                                         │  (Shifts physics logits only)      │
                                                                         └────────────────────────────────────┘
```

---

## Live Closed-Loop Showcase *(Post-Submission Extension)*

> **Scope Note:** Closed-loop robotic control is listed as future work in Section 10 of the submitted manuscript ([`CMP-Architecture.pdf`](CMP-Architecture.pdf)). The demonstration below documents an ongoing post-submission validation of **Late-Layer CMP (`L12–23` + `LRP-KV`)** on frozen `Qwen2.5-0.5B` in MuJoCo `FetchReach-v4`:
> - **Control Accuracy:** **`100.0%`** ID (`3.0 mm` mean error) and **`100.0%`** OOD under `0.70×` actuator gain shift (`2.7 mm` error) vs. `0.0%` (`131–157 mm`) for serialized text-only control.
> - **Live Gate Selectivity:** **`1,619×`** (`ρ = 0.8439` during physical control vs. `ρ = 0.0005` on English tokens) with active unmasked physical slots.
> - **Language Preservation:** Held-out English perplexity **`29.55`** (frozen base: `29.97`; unrouted slots: `84.01`).

https://github.com/user-attachments/assets/e4693e95-bd2b-4a7b-bd8a-5e5b50a1dc9b

*Direct video file:* [`cmp_showcase_720p.mp4`](cmp_showcase_720p.mp4)

---

## Key Scientific Findings

* **Depth-Selective Grounding Advantage at 7B:** On continuous 3-observable chaotic gravitational forecasting under a well-posed gravitational shift ($G = 1.0 \to 1.35$, 10 seeds on an A100-40GB), CMP on frozen `Qwen2.5-7B` significantly outperforms a norm-matched prefix baseline (Holm-Bonferroni adjusted two-sided Wilcoxon $p = 0.00586$, Mann-Whitney $U$ $p = 0.00580$) with **$4.0\times$ lower OOD variance**, winning 10/10 seeds. A fairly tuned, warm-started interleaved Flamingo baseline is competitive on regression ($p = 0.551$); CMP's advantages are architectural and linguistic—zero insertion of cross-attention sublayers into the frozen backbone and token-level language preservation.
* **Emergent Upper-Layer Specialization & Late-Layer Compression:** Trained with no layer-specific penalty and no positive gate target (driven solely by the physics forecasting loss paired with one-sided $L_1$ sparsity on English tokens), `LRP-KV` spontaneously concentrates physical attention in upper layers: on `Qwen2.5-7B`, the mean physics-to-English gate ratio reaches **$169.7\times$** over `L18–L27` (peaking at **$2{,}592\times$** in `L21`). Restricting injection to the upper half (`L14–L27`) cuts trainable parameters and physical KV memory by **48.8%** (`2.00M → 1.03M`) with statistically indistinguishable OOD accuracy ($p = 0.922$) while removing **96.5%** of unrouted WikiText-2 perplexity degradation (`71.11 → 13.37` vs. frozen base `11.27`).
* **Negative Result on Symplectic Encoding:** At exact matched parameter count (`40,324` params, 10 seeds), an unconstrained linear mixing layer outperforms a Cayley symplectic coupling layer ($2.0821$ vs. $2.6380$ OOD MSE, $p = 0.5566$) while training **41% faster** (`25.8 s` vs. `36.5 s`). Exact $E(3)$-invariance (verified to $2.50 \times 10^{-16}$ in `float64`) and multi-head QK-Norm—not symplectic parameterization—drive encoder generalization, reducing OOD error by **$3.6\times$** over a matched `Sparse EGNN` (Holm $p = 0.0410$).
* **Honest End-to-End Real-Time Accounting:** Separating real $O(N \log N)$ Morton graph construction, `SE-PPE` encoding, KV projection, and the real frozen LLM forward pass shows that Late-Layer `Phys2KV` fits the 60 Hz (`16.67 ms`) budget up to **`N = 8,192`** (`14.81 ms` on 7B; `14.33 ms` on 0.5B), while full 7B autoregressive decoding runs at `54.71–69.56 ms` (`~15–21 Hz`). This rate mismatch directly motivates asynchronous dual-rate decoupling via `TBAR`.

---

## Empirical Summary (NVIDIA A100-SXM4-40GB)

### 1. Primary Grounding Benchmark — `Qwen2.5-7B` ($G = 1.0 \to 1.35$, 10 Seeds)

| Method | Trainable Params | ID MSE ($R^2$) ↓ | OOD MSE ($R^2$) ↓ | Max $SO(3)$ Gap | WikiText-2 PPL ↓ | Holm $p$ *(vs. CMP All)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CMP All-Layer (`28L + LRP-KV`)** | `2,003,708` | `0.2656 ± 0.0146` (`0.794`) | **`1.1854 ± 0.0817`** (`0.555`) | `3.0e-3` | `15.78 ± 0.53` | — |
| **CMP Late-Layer (`L14–27 + LRP-KV`)** | **`1,025,248` (`-48.8%`)** | `0.2553 ± 0.0189` (`0.802`) | **`1.1999 ± 0.1124`** (`0.550`) | `3.1e-3` | **`13.37 ± 0.36`** | `0.922` |
| CMP Unrouted (`28L`, $n=3$) | `1,903,328` | `0.2545 ± 0.0111` (`0.802`) | `1.1727 ± 0.0967` (`0.560`) | `2.5e-3` | `71.11 ± 64.51` | — |
| Prefix (Norm-Matched) | `2,006,300` | `0.3061 ± 0.0489` (`0.762`) | `1.3924 ± 0.1636` (`0.477`) | `3.2e-3` | — | **`0.00586`** |
| Flamingo (Tuned, `4×` Gated XAttn) | `1,943,688` | `0.2483 ± 0.0049` (`0.807`) | `1.2307 ± 0.0666` (`0.538`) | `2.1e-3` | — | `0.551` |
| *Frozen Base Reference (`13,734` tokens)* | — | — | — | — | *`11.27`* | — |

> **Secondary `Qwen2.5-0.5B` Multi-Baseline Suite (10 Seeds):** CMP (`0.4584 ± 0.1677`) significantly outperforms tuned Flamingo (`0.8250`, Holm $p = 0.0117$) and serialized `Text + LoRA` (`1.8975`, $4.1\times$ higher error, Holm $p = 0.0078$), while tying Norm-Matched Prefix (`0.4419`, $p = 0.750$). Late-Layer `LRP-KV` (`L12–23`, `-45.8%` params) keeps WikiText-2 PPL at **`23.83 ± 0.54`** (frozen base: `22.88`; unrouted: `132.80 ± 37.14`).
>
> **Note on the $SO(3)$ Gap:** Standalone `SE-PPE` is $E(3)$-invariant to machine precision (`2.53e-7` in `float32`, `2.50e-16` in `float64`). The `2.1e-3–3.2e-3` shift inside `Qwen2.5-7B` arises purely from `bfloat16` quantization ($\epsilon \approx 7.8 \times 10^{-3}$) propagated across 28 frozen layers.

---

### 2. Standalone Encoder Ablation & GPU Scaling

| Encoder Variant (`N=64, k=16, ΔT=20`) | Params | ID MSE ↓ | OOD MSE ↓ | Train Time | Holm $p$ *(vs. Linear)* | Scaling at `N = 4,096` (`d=128, k=32`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SE-PPE (Linear, Adopted)** | `40,324` | `0.1956 ± 0.0065` | **`2.0821 ± 1.5295`** | `25.8 s` | — | **`7.50 ms`** (`696.2 MB`, incl. `1.54 ms` Morton) |
| SE-PPE (Cayley Ablation) | `40,324` | `0.1953 ± 0.0081` | `2.6380 ± 2.3622` | `36.5 s` | `0.5566` | — |
| Sparse EGNN (`k=16`) | `41,075` | `0.2111 ± 0.0064` | `7.5401 ± 4.8264` | `19.7 s` | **`0.0410`** | `4.40 ms` (`692.7 MB`, incl. `1.54 ms` Morton) |
| Dense EGNN (`k=63`) | `41,075` | `0.2363 ± 0.0077` | `1.6917 ± 0.6849` | `19.8 s` | `1.000` | **`OOM` on A100-40GB** (`87.29 ms` at `N=2,048`) |

---

### 3. Honest End-to-End Latency (`Qwen2.5-7B`, A100-40GB) & `TBAR` Audit

| Bodies $N$ | `Phys2KV` (28L) | `Phys2KV` (Late 14L) | True E2E (+7B 1-tok, 28L) | True E2E (+7B 1-tok, Late 14L) |
| :---: | :---: | :---: | :---: | :---: |
| `64` | **8.16 ms** | **5.11 ms** | 61.41 ms | 49.99 ms |
| `512` | **9.45 ms** | **6.37 ms** | 62.70 ms | 51.25 ms |
| `2,048` | **10.67 ms** | **7.51 ms** | 63.92 ms | 52.40 ms |
| `4,096` | **13.00 ms** | **9.83 ms** | 66.25 ms | **54.71 ms** (`-17.4%`) |
| `8,192` | 17.85 ms | **14.81 ms** *(≤ 60 Hz)* | 71.10 ms | 59.69 ms |
| `16,384` | 27.81 ms | 24.67 ms | 81.06 ms | 69.56 ms |

* **Native C++17 `TBAR` Audit (`N = 4,096`, `102,400 B` page-aligned slots, `24,576` floats/slot):**
  * *Pass 1 (Full-Payload Integrity):* `50,000` full-payload reads against `59,234` concurrent writer frames — **`0` torn frames, `0` torn words, `0` SeqLock retries, `0` monotonicity violations**.
  * *Pass 2 (Wait-Free Handoff Latency):* `1,000,000` `acquire()` calls against `33,024` live writer frames — mean **`0.0328 µs`** (`p50 = 0.0300 µs`, `p99 = 0.1290 µs`, `p99.9 = 0.1600 µs`).

---

## Repository Layout

```text
CMP-Architecture/
├── CMP-Architecture.pdf                 # Complete 17-page manuscript
├── cmp_showcase_720p.mp4                # Post-submission closed-loop FetchReach showcase (720p)
├── cmp/
│   ├── se_ppe.py                        # Multi-head E(3)-invariant SE-PPE encoder (Linear & Cayley ablation)
│   ├── spatial_graph.py                 # GPU O(N log N) Morton Z-order sparse force graph
│   ├── baselines.py                     # Sparse & Dense EGNN baselines
│   └── yoshida.py                       # Fourth-order Yoshida symplectic integrator
├── tbar/
│   ├── tbar.hpp                         # Page-aligned SPSC triple-buffered atomic ring (C++17)
│   └── stress_test.cpp                  # Two-pass full-payload integrity & handoff latency audit
├── experiments/
│   ├── run_encoder_benchmark.py         # 10-seed encoder ablation & honest GPU scaling suite
│   ├── run_lrp_kv_05b.py                # 10-seed Qwen2.5-0.5B multi-baseline & WikiText-2 suite
│   └── run_lrp_kv_7b.py                 # 10-seed Qwen2.5-7B grounding, 28-layer gates & E2E timing
├── scripts/
│   ├── test_invariance.py               # Machine-precision E(3) invariance audit (float32 / float64)
│   └── generate_figures.py              # Reproduces Figures 1–6 directly from results/*.json
├── results/
│   ├── encoder_benchmark_10seeds.json   # Archived raw 10-seed encoder & scaling results
│   ├── lrp_kv_core_suite_05b_saved.json # Archived raw 10-seed Qwen2.5-0.5B results
│   └── lrp_kv_7b_suite.json             # Archived raw 10-seed Qwen2.5-7B results
├── requirements.txt
└── LICENSE
```

---

## Reproducibility

```bash
git clone [https://github.com/fDg21G/CMP-Architecture.git](https://github.com/fDg21G/CMP-Architecture.git)
cd CMP-Architecture
pip install -r requirements.txt
```

### 1. Verify C++17 Lock-Free Ring Integrity & Handoff Latency
```bash
g++ -O3 -std=c++17 -pthread tbar/stress_test.cpp -o tbar_stress
./tbar_stress
```

### 2. Verify Machine-Precision $E(3)$ Invariance
```bash
python scripts/test_invariance.py
```

### 3. Regenerate Publication Figures Directly from Archived A100 JSONs
```bash
python scripts/generate_figures.py
```

### 4. Re-Run Full 10-Seed GPU Benchmarks
```bash
# Axis 2: 10-seed encoder ablation (Linear vs. Cayley vs. Sparse/Dense EGNN) + Morton scaling
python experiments/run_encoder_benchmark.py --seeds 10

# Axis 3 (Secondary): 10-seed Qwen2.5-0.5B multi-baseline + WikiText-2 PPL + E2E timing
python experiments/run_lrp_kv_05b.py

# Axis 3 (Primary, requires >= 24 GB VRAM; benchmarked on A100-SXM4-40GB):
python experiments/run_lrp_kv_7b.py
```

---

## Scope & Limitations

All dynamics evaluated in the submitted manuscript are simulated; physical robotic hardware is not evaluated here, and closed-loop control over delayed streams remains an active post-submission extension (previewed above). `TBAR` currently targets a single-writer/single-reader (SPSC) topology. At 7B scale, CMP's statistically significant OOD advantage over Norm-Matched Prefix (`p = 0.00586`) is established on one physical regime shift ($G = 1.0 \to 1.35$), and the 28-layer routing profile is reported as a single-seed mechanistic observation rather than a controlled causal ablation.

---

## Citation

```bibtex
@article{rharbi2026cmp,
  title   = {Continuous Memory Projection: Depth-Selective Logit-Routed KV Grounding for Frozen Language Models},
  author  = {Rharbi, Houssam},
  year    = {2026},
  note    = {Submitted to Neural Networks (Elsevier)},
  url     = {[https://github.com/fDg21G/CMP-Architecture](https://github.com/fDg21G/CMP-Architecture)}
}
```

---

## License & Acknowledgments

Released under the [MIT License](LICENSE). All raw experimental JSON logs are archived under `results/` for full auditability. Grateful thanks to the open-source scientific computing community for the foundational tools enabling this work, and enduring gratitude to Marwa for inspiring the journey behind it.

