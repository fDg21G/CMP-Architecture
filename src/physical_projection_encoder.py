# physical_projection_encoder.py
# AXIS 2: Hamiltonian Force-Biased Projection Encoder

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

class SymplecticCouplingLayer(nn.Module):
    def __init__(self, half_dim: int):
        super().__init__()
        self.half_dim = half_dim
        self.A = nn.Parameter(torch.zeros(half_dim, half_dim))
        nn.init.orthogonal_(self.A, gain=0.1)
        self.norm_q = nn.LayerNorm(half_dim)
        self.norm_p = nn.LayerNorm(half_dim)

    @property
    def J(self) -> torch.Tensor:
        """Skew-symmetric coupling matrix. Guarantees symplectic structural bias."""
        return self.A - self.A.T

    def forward(self, h_q: torch.Tensor, h_p: torch.Tensor) -> torch.Tensor:
        J = self.J
        h_q = self.norm_q(h_q)
        h_p = self.norm_p(h_p)
        h_q_coupled = h_q + (h_p @ J.T)
        h_p_coupled = h_p - (h_q @ J.T)
        return torch.cat([h_q_coupled, h_p_coupled], dim=-1)

class ForceBiasedBodyAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.force_weight = nn.Parameter(torch.tensor(0.1))
        self.head_scales = nn.Parameter(torch.ones(n_heads))

    def forward(self, x: torch.Tensor, log_force: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        H, Hd = self.n_heads, self.head_dim
        q, k, v = self.qkv(x).split(D, dim=-1)
        q = q.view(B, N, H, Hd).transpose(1, 2)
        k = k.view(B, N, H, Hd).transpose(1, 2)
        v = v.view(B, N, H, Hd).transpose(1, 2)

        logits = q @ k.transpose(-2, -1) * self.scale
        physics_bias = self.force_weight * self.head_scales.view(1, H, 1, 1) * log_force.unsqueeze(1)
        logits = logits + physics_bias

        attn = self.dropout(F.softmax(logits, dim=-1))
        out = attn @ v
        out = out.transpose(1, 2).reshape(B, N, D)
        return self.out_proj(out)

class StateSlotAggregator(nn.Module):
    def __init__(self, dim: int, n_slots: int, n_heads: int):
        super().__init__()
        self.n_slots = n_slots
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = self.head_dim ** -0.5
        self.slot_queries = nn.Parameter(torch.empty(1, n_slots, dim))
        nn.init.trunc_normal_(self.slot_queries, std=0.02)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim)
        self.norm_out = nn.LayerNorm(dim)

    def forward(self, body_emb: torch.Tensor) -> torch.Tensor:
        B, N, D = body_emb.shape
        H, Hd, K = self.n_heads, self.head_dim, self.n_slots
        q = self.slot_queries.expand(B, -1, -1).view(B, K, H, Hd).transpose(1, 2)
        k = self.to_k(body_emb).view(B, N, H, Hd).transpose(1, 2)
        v = self.to_v(body_emb).view(B, N, H, Hd).transpose(1, 2)

        attn = F.softmax(q @ k.transpose(-2, -1) * self.scale, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, K, D)
        return self.norm_out(self.out_proj(out))

class PhysicalProjectionEncoder(nn.Module):
    def __init__(self, dim: int = 256, n_slots: int = 64, n_heads: int = 4, n_layers: int = 2, dropout: float = 0.0):
        super().__init__()
        half = dim // 2
        # FIX: Input is 4-dimensional (3D coords + 1D mass)
        self.q_proj = nn.Sequential(nn.Linear(4, half, bias=False), nn.SiLU(), nn.Linear(half, half, bias=False))
        self.p_proj = nn.Sequential(nn.Linear(4, half, bias=False), nn.SiLU(), nn.Linear(half, half, bias=False))
        self.symp_coupling = SymplecticCouplingLayer(half)

        self.body_attn = nn.ModuleList([ForceBiasedBodyAttention(dim, n_heads, dropout) for _ in range(n_layers)])
        self.pre_norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(n_layers)])
        self.ffns = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 4 * dim, bias=False), nn.GELU(), nn.Linear(4 * dim, dim, bias=False)) 
            for _ in range(n_layers)
        ])
        self.aggregator = StateSlotAggregator(dim, n_slots, n_heads)

    @staticmethod
    def _compute_force_bias(F_matrix: torch.Tensor) -> torch.Tensor:
        return torch.log1p(torch.norm(F_matrix, dim=-1))

    def forward(self, q: torch.Tensor, p: torch.Tensor, F: torch.Tensor, masses: torch.Tensor) -> torch.Tensor:
        total_mass = masses.sum(dim=1, keepdim=True).clamp(min=1e-8)
        com = (q * masses).sum(dim=1, keepdim=True) / total_mass
        q_rel = q - com

        # FIX: Inject mass directly into embeddings to preserve inertia
        q_input = torch.cat([q_rel, masses], dim=-1)
        p_input = torch.cat([p, masses], dim=-1)

        h_q = self.q_proj(q_input)
        h_p = self.p_proj(p_input)

        h = self.symp_coupling(h_q, h_p)
        log_force = self._compute_force_bias(F)

        for attn, norm, ffn in zip(self.body_attn, self.pre_norms, self.ffns):
            h = h + attn(norm(h), log_force)
            h = h + ffn(h)

        return self.aggregator(h)