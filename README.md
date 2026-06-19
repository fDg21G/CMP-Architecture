# Continuous Memory Projection (CMP)
**Zero-Copy Spatial Grounding of Large Language Models via Symplectic Cross-Attention**

![Status: Preprint](https://img.shields.io/badge/Status-Preprint-blue)
![Architecture: Systems & ML](https://img.shields.io/badge/Architecture-Systems_%26_ML-darkred)

This repository contains the architectural specification and proof-of-concept components for **Continuous Memory Projection (CMP)**, a framework designed to eliminate the "Serialization Trap" when grounding LLMs in continuous physical simulations (e.g., 60 FPS N-body engines).

## 📄 The Whitepaper
The complete mathematical formulation, lock-free concurrency proofs, and architectural blueprints are available in the preprint:
> **[Read the CMP Whitepaper (PDF)](./paper/Continuous%20Memory%20Projection.pdf)**

## 🛠️ Core Components
The architecture is built on three axes (source code available in /src):
1. **AXIS 3 (TBAR):** A lock-free, triple-buffered C++11 atomic ring gated by RK4 integration boundaries (shared_physics_bus.h).
2. **AXIS 2 (PPE):** A Physical Projection Encoder utilizing symplectic coupling and force-biased attention (physical_projection_encoder.py).
3. **AXIS 1 (KV-Injection):** Layer-wise cross-attention injection bypassing the LLM tokenizer for LLaMA/Mistral architectures (cmp_axis1_injection.py).

*Author: Houssam Rharbi - Independent Systems Researcher*
