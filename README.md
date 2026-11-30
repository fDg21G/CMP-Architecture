<div align="center">

# Continuous Memory Projection (CMP)

### Zero-Copy Spatial Grounding of Large Language Models via Symplectic Encoding and Logit-Routed KV Injection

**Houssam Rharbi**  
*CPGE Al Khansaa, Casablanca, Morocco*

[![Standard](https://img.shields.io/badge/C%2B%2B-17-1f2937.svg?style=flat-square)](tbar/)
[![Framework](https://img.shields.io/badge/PyTorch-2.4%2B-1f2937.svg?style=flat-square)](cmp/)
[![Architecture](https://img.shields.io/badge/Backbones-Qwen2.5%20%7C%20TinyLlama-374151.svg?style=flat-square)](#empirical-summary)
[![License](https://img.shields.io/badge/License-MIT-4b5563.svg?style=flat-square)](#license)

</div>

---

## Abstract

Autoregressive language models perceive continuous physical systems through a single, lossy bottleneck: textual serialization. When the underlying world is a 60 Hz dynamical integrator ($S_t \in \mathbb{R}^{N \times 6}$), formatting state into strings and tokens destroys phase-space metric topology, severs integration causality, and violates hard real-time latency budgets—a failure mode we term the **Serialization Trap**.

**Continuous Memory Projection (CMP)** eliminates tokenization from the physics-to-language pathway through a strict three-axis data-flow architecture:

```text
  Yoshida-4 Engine (60 Hz)
            │  S_t ∈ R^(N × 6)
            ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │  AXIS 1 · TBAR   Page-aligned (4096 B) triple-buffered SPSC ring    │
  │                  Wait-free O(1) atomic handoff (0.155 µs on T4)     │
  └─────────────────────────────────────────────────────────────────────┘
            │  zero-copy slot view
            ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │  AXIS 2 · SE-PPE Exact E(3)-invariant features · O(N·k) force graph │
  │                  Local Cayley coupling M ∈ Sp(2m, R) · QK-Norm      │
  └─────────────────────────────────────────────────────────────────────┘
            │  Z_t ∈ R^(K × d),  K ≪ N
            ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │  AXIS 3 · LRP-KV Per-layer GQA KV injection (ℓ ∈ L_phys)            │
  │                  Pre-RoPE physics queries · logit shift +log ρ_i^ℓ  │
  │                  Depth-Selective Late-Layer option (ℓ ≥ Λ / 2)      │
  └─────────────────────────────────────────────────────────────────────┘
            │  frozen LLM weights (0.5B – 7B)
            ▼
     Grounded Generation  &  Preserved General-Domain Language
```

---

## Core Architectural Contributions

1. **Wait-Free Real-Time Memory Substrate (`TBAR`, Axis 1).**  
   Every buffer slot is padded and aligned to an integer multiple of the 4096 B host page size (`102,400 B` per slot at $N=4096$) for external GPU zero-copy import. State publication is gated strictly on fourth-order Yoshida symplectic commit boundaries, with a three-slot permutation invariant guaranteeing race-free, wait-free $O(1)$ reader handoff alongside an epoch SeqLock as defense in depth.

2. **Symmetry-Aware Physical Projection Encoder (`SE-PPE`, Axis 2).**  
   Compresses $N$-body phase space into $K \ll N$ permutation- and $E(3)$-invariant latent slots over a sparse top-$k$ force graph ($k=32$, reducing graph memory at $N=4096$ from `192 MB` to `1.00 MB`). Body features pass through an exact local symplectic linear map $M = (I - X)^{-1}(I + X) \in Sp(2m, \mathbb{R})$ with $X = \Omega S$ ($S = S^\top$), followed by QK-normalized sparse attention that leaves the value path unnormalized to preserve physical scale.

3. **Logit-Routed Partitioned Attention & Late-Layer Grounding (`LRP-KV`, Axis 3).**  
   Projects slots directly into each injected layer's Grouped Query Attention (GQA) Key/Value space using pre-RoPE queries against unrotated physical keys, bypassing frozen natural-language FFNs. A lightweight linear router adds $\log \rho_i^{(\ell)}$ exclusively to physics logits under one-sided sparsity regularization—receiving no positive supervision on physics tokens. Because routing specializes sharply with depth (up to **$1{,}188\times$** on `Qwen2.5-7B`), **Depth-Selective Late-Layer CMP** restricts injection to the upper half of the decoder ($\ell \ge \Lambda/2$), leaving early syntactic layers on native FlashAttention.

---

## Empirical Summary

### 1. Scaling Divergence Across Frozen Backbones ($N$-Body OOD Prediction)

Trained at matched parameter budgets on frozen backbones (`bfloat16` on A100 for 7B; `float16` on T4 for 0.5B–1.5B). Lower OOD MSE is better; strict accuracy chance level is `10%`.

| Method | Qwen2.5-0.5B (5 seeds) | TinyLlama-1.1B (5 seeds) | Qwen2.5-1.5B (5 seeds) | Qwen2.5-7B OOD MSE ↓ | Qwen2.5-7B ID Acc (%) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CMP (All Layers)** | $0.0223 \pm 0.0245$ | $0.0156 \pm 0.0099$ | **$0.0179 \pm 0.0110$** | **$0.0118 \pm 0.0084$** *(10 seeds, 1.89M)* | **$70.13 \pm 4.50$** |
| **Late-Layer CMP (`L14–27`)** | — | — | — | $0.0420 \pm 0.0653$ *(10 seeds, 964K, $-49\%$)* | $68.50 \pm 5.10$ |
| **Prefix Injection (LLaVA-style)** | $0.0194 \pm 0.0185$ | $0.0148 \pm 0.0109$ | $0.0235 \pm 0.0153$ | $0.0246 \pm 0.0268$ *(10 seeds, 1.90M)* | $61.19 \pm 15.84$ |
| **Flamingo Cross-Attn** | $0.1724 \pm 0.0786$ | $0.0461 \pm 0.0488$ | $0.1021 \pm 0.1002$ | $0.1195 \pm 0.0788$ *(5 seeds, 1.87M)* | $64.25 \pm 4.26$ |
| **Serialized Text + LoRA** | $0.0360 \pm 0.0150$ | — | — | — | *(0.5B ID: $9.75\%$ vs. $73.25\%$ CMP)* |

* **Statistical transparency (7B, 10 seeds):** All-layer CMP lowers mean OOD MSE by **$2.1\times$** over prefix injection ($0.0118$ vs. $0.0246$) and reduces in-distribution accuracy variance by **$12.4\times$** ($4.50^2$ vs. $15.84^2$). Because prefix performance is highly bimodal across seeds, the paired Wilcoxon signed-rank test remains marginal ($p = 0.080$ one-sided, $p = 0.160$ two-sided; not significant at $\alpha = 0.05$). Against the 5-seed Flamingo baseline, CMP lowers mean OOD error by **$10.1\times$** (original 5-seed Mann-Whitney $p = 0.00794$).
* **Mechanistic diagnosis:** Layer-wise hidden-state audits on `Qwen2.5-7B` reveal that prefix pseudo-tokens undergo a **$67.92\times$ norm shock** relative to native text states at layer 0 (decaying to $2.71\times$ at `L7` and $0.92\times$ at `L28`) while inter-slot cosine similarity stays collapsed within **$0.952\text{–}0.995$** across all 28 layers.
* **Depth-selective trade-off:** On `Qwen2.5-7B`, Late-Layer CMP retains in-distribution stability ($68.50 \pm 5.10\%$) at half the parameters and physical KV memory, but exhibits sensitivity to outlier seeds out of distribution ($0.0420 \pm 0.0653$). All-layer injection is preferred when maximum 7B OOD robustness is required.

---

### 2. Language Preservation & Cache Staleness (`Qwen2.5-0.5B`, Active Slots, No Mask)

Evaluated on 120 held-out `WikiText-2` test passages (`13,438` tokens) and 150 `ARC-Easy` questions (3 seeds); open-domain router calibration uses 64 disjoint `WikiText-2` training passages.

| Configuration | WikiText-2 PPL ↓ | ARC-Easy Acc (%) ↑ | Unseen Phys ID Acc (%) ↑ | Physical KV Memory / Refresh |
| :--- | :---: | :---: | :---: | :---: |
| Frozen Base *(text-only / masked ref.)* | `22.99` | `55.33` | — | — |
| CMP Unrouted (`24L`) | $208.48 \pm 59.63$ | $33.11 \pm 2.14$ | `21.67` | $1.0\times$ |
| CMP + LRP-KV (`24L`, 6-sentence cal.) | $61.74 \pm 38.42$ | $46.56 \pm 7.31$ | `28.00` | $1.0\times$ |
| CMP + LRP-KV (`24L`, WT2-train cal.) | $27.89 \pm 1.55$ | $53.33 \pm 2.00$ | **`46.25`** | $1.0\times$ |
| **Late-Layer LRP-KV (`L12–23`, WT2-train cal.)** | **`23.55 ± 0.49`** | **`54.22 ± 2.04`** | `36.25` | **$-50\%$ VRAM / $2.02\times$ faster** |

* **Cache staleness:** LRP-KV reduces mid-generation refresh KL divergence by **$23.3\times\text{–}26.0\times$** over $L_{\text{ctx}} \in [32, 384]$, and by **$38.2\times$** in mixed multi-turn dialogue.
* **Emergent depth routing:** Without positive router supervision, upper-layer physics-to-English gate selectivity increases from **$141\times$** (`L16–L23`, `0.5B`) to **$1{,}188\times$** (`L18–L27`, `7B`: $0.5944$ vs. $0.0005$).

---

### 3. Unified MuJoCo Dynamics & Real-Time Systems Benchmarks

* **Articulated dynamics (`Pre-RoPE + LRP-KV + Articulated Cayley Encoder`, $1.4\times g$ OOD, 5 seeds):**
  * `Hopper-v5`: $(3.81 \pm 0.19) \times 10^{-4}$ vs. $(4.64 \pm 0.46) \times 10^{-4}$ for Prefix (Mann-Whitney $p = 0.00397$, Wilcoxon $p = 0.03125$).
  * `Walker2d-v5`: $0.0051 \pm 0.0005$ vs. $0.0063 \pm 0.0008$ for Prefix (Mann-Whitney $p = 0.01587$, Wilcoxon $p = 0.06250$).
* **Zero-copy handoff ($N = 4096$):** `0.155 µs` on Tesla T4 ($12.4\times$ faster than DLPack, $437.5\times$ faster than binary H2D, vs. `28.7 ms` JSON serialization); native C++17 OS-contention benchmark averages **`0.028 µs`** (`p99 = 0.200 µs`) with **`0 / 10^6`** torn reads and **`0 / 10^6`** SeqLock retries.
* **60 Hz real-time pipeline scaling (`A100-SXM4-40GB`, $d=128, K=64, k=32$):**

| Bodies $N$ | SE-PPE Alone (ms) | 0.5B `24L` Pipeline (ms) | 7B Full `28L` Interface (ms) | 7B Late `14L` Interface (ms) | 60 Hz Budget (`16.67 ms`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `64` | `2.28` | `6.11` | `8.53` | `5.68` | Pass |
| `4,096` | `4.30` | `6.44` (`8.24` clean) | `7.74` | `5.85` | Pass *(Dense EGNN: OOM on 15 GB)* |
| `8,192` | `7.03` | `7.85` | `8.12` | `7.56` | Pass |
| `16,384` | `13.29` | **`14.04`** | **`14.53`** | **`13.98`** | Pass *(Dense EGNN: $>240$ GB est.)* |

> **Scope note:** Sequential pipeline times above cover `TBAR + SE-PPE + per-layer KV projection + LRP-KV router` up to KV-cache population and exclude the autoregressive transformer forward pass. Live $O(K)$ cache overwrite takes `4.452 ms` at $L=4096$ (**$71.6\times$** faster than `318.760 ms` causal re-prefill); Late-Layer halves KV-projection latency ($2.02\times$ on `0.5B`; $1.90\times$ KV / $1.88\times$ router on `7B`).

---

## Repository Structure

```text
CMP-Architecture/
├── tbar/
│   ├── tbar.hpp                      # Axis 1: Page-aligned SPSC atomic ring & SeqLock guard (C++17)
│   └── stress_test.cpp               # 10^6 cross-thread contention & torn-read verification harness
├── cmp/
│   ├── __init__.py
│   ├── yoshida.py                    # 4th-order Yoshida symplectic integrator, RK4, Hamiltonian audit
│   ├── se_ppe.py                     # Axis 2: SE-PPE, CayleySp(2m,R) coupling, ArticulatedCayleyEncoder
│   └── lrp_kv.py                     # Axis 3: GQA KV adapter, pre-RoPE attention, LRP-KV, Late-Layer CMP
├── scripts/
│   └── verify_symplectic.py          # Section 9.8 numerical verification (Yoshida-4 & Cayley defect)
├── results/
│   ├── cmp_invention_a100.json       # 7B mechanistic probe, 28L routing profile, 0.5B Late-Layer NLP audit
│   ├── hopper_v5_exact.json          # Unified MuJoCo Hopper-v5 5-seed evaluation
│   └── cmp_q1_final_7b_closure.json  # 10-seed Qwen2.5-7B statistical closure & 7B 60 Hz interface timing
├── requirements.txt
└── README.md
```

---

## Installation & Verification

### 1. Environment Setup

```bash
git clone [https://github.com/fDg21G/CMP-Architecture.git](https://github.com/fDg21G/CMP-Architecture.git)
cd CMP-Architecture
pip install -r requirements.txt
```

### 2. Native C++17 Lock-Free Contention Audit (Axis 1)

Compiles and executes $10^6$ contested reader acquisitions against a continuous $N=4096$ writer thread, asserting 4096 B page alignment, zero torn reads, and monotonic frame progression:

```bash
g++ -O3 -std=c++17 -pthread tbar/stress_test.cpp -o tbar_stress
./tbar_stress
```

### 3. Symplectic Structure Verification (Section 9.8)

Verifies both $\max \Vert{}M^\top \Omega M - \Omega\Vert{}_\infty$ and $\vert{}\det M - 1\vert{}$ of the Cayley coupling layer ($d=256$, 20 initializations, `float32`) and compares 1000-step `float64` energy drift between Yoshida-4 and RK4:

```bash
python scripts/verify_symplectic.py
```

### 4. Minimal Usage Example (Axes 2 & 3)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from cmp import CMPAdapter, SEPPEEncoder, build_rope_inv_freq, forward_with_cmp, yoshida4_step

device = torch.device("cuda")
model_id = "Qwen/Qwen2.5-0.5B"
tok = AutoTokenizer.from_pretrained(model_id)
llm = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16).to(device).eval()
for p in llm.parameters():
    p.requires_grad = False

cfg = llm.config
inv_freq = build_rope_inv_freq(cfg.hidden_size // cfg.num_attention_heads, cfg.rope_theta, device)

# Axis 2: Symmetry-aware sparse encoder
encoder = SEPPEEncoder(d=64, num_slots=8, k_neighbors=16).to(device)

# Axis 3: Depth-Selective Late-Layer CMP (upper half of decoder layers only)
late_layers = range(cfg.num_hidden_layers // 2, cfg.num_hidden_layers)
adapter = CMPAdapter(
    num_layers=cfg.num_hidden_layers,
    hidden_size=cfg.hidden_size,
    num_kv_heads=cfg.num_key_value_heads,
    head_dim=cfg.hidden_size // cfg.num_attention_heads,
    d_enc=64,
    active_layers=late_layers,
    use_router=True,
).to(device)

# Advance a 32-body system one Yoshida-4 step and ground a frozen LLM forward pass
q = torch.randn(1, 32, 3, device=device)
p = torch.randn(1, 32, 3, device=device) * 0.5
m = torch.ones(1, 32, 1, device=device)
q, p, pair_force = yoshida4_step(q, p, m, dt=0.02)

slots = encoder(torch.cat([q, p], dim=-1), pair_force)
kv_phys = adapter.project_kv(slots, dtype=torch.float16)

prompt_ids = tok("Estimate future spatial dispersion decile (0-9): ", return_tensors="pt").input_ids.to(device)
logits, mean_gate, _ = forward_with_cmp(llm, prompt_ids, inv_freq, kv_phys=kv_phys, routers=adapter.router_map())
```

---

## Scope and Known Limitations

In keeping with the manuscript (Section 10), users and reviewers should note the following experimental boundaries:

* **Small-$N$ accuracy trade-off:** At $N = 64$, a dense EGNN achieves lower OOD MSE than sparse `SE-PPE` ($0.1633$ vs. $0.3872$); `SE-PPE` trades small-graph density for linear scaling into the $N \in [4096, 16{,}384]$ regime where dense message passing exceeds GPU memory.
* **Domain modularity:** `SE-PPE` targets particle systems ($N$-body); MuJoCo evaluations pair the local Cayley layer and an unchanged Axis 3 (`Pre-RoPE + LRP-KV`) with an articulated-body encoder.
* **Concurrency & hardware scope:** `TBAR` implements a single-writer/single-reader (SPSC) topology. All dynamical benchmarks are simulated; physical robotic deployment, multi-reader rings, and distributed multi-GPU Barnes-Hut trees ($N > 10^5$) remain future work.

---

## Citation

If you build upon this architecture, the `TBAR` concurrency harness, or the `LRP-KV` routing mechanism, please cite:

```bibtex
@article{rharbi2026cmp,
  title   = {Continuous Memory Projection: Zero-Copy Spatial Grounding of Large Language Models via Symplectic Encoding and Logit-Routed KV Injection},
  author  = {Rharbi, Houssam},
  journal = {Preprint},
  year    = {2026},
  url     = {[https://github.com/fDg21G/CMP-Architecture](https://github.com/fDg21G/CMP-Architecture)}
}
```

## License

Released under the **MIT License**.
