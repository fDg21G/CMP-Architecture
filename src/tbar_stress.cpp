# =============================================================================
# src/cmp_architecture.py
# Reference PyTorch Implementation of Continuous Memory Projection (CMP v9):
#   - Section 4.3: Fourth-Order Yoshida Symplectic Integrator (+ RK4 comparator)
#   - Section 5.2: Local Cayley Symplectic Coupling M in Sp(2m, R) (Prop. 1)
#   - Section 5.3-5.4: Sparse Top-k Force-Biased QK-Norm PPE (No Hand-Crafted Moments)
#   - Section 9.1-9.2: EGNN Encoder & Articulated Generalized-Coordinate Encoder
#   - Section 6: Axis 3 Layer-Wise GQA KV-Prefix Injection (Key-LN, Value-Gate,
#                Null-RoPE, Amortized O(K) Refresh, & Text-Only Slot Masking)
#   - Section 7: Five-Term Composite Objective (Dimensionally Consistent Eq. 7-11)
# =============================================================================
import math
from typing import List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------------------------------------------------------
# Section 4.3 & 9.3: Yoshida-4 Symplectic Integrator & RK4 Comparator
# -----------------------------------------------------------------------------
class Yoshida4Integrator:
    W1 = 1.0 / (2.0 - (2.0 ** (1.0 / 3.0)))
    W0 = 1.0 - 2.0 * W1

    def __init__(self, G: float = 1.0, softening: float = 0.15):
        self.G = G
        self.softening = softening

    def forces_and_potential(
        self, q: torch.Tensor, m: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dq = q.unsqueeze(2) - q.unsqueeze(1)  # [B, N, N, 3]
        d2 = (dq ** 2).sum(dim=-1) + (self.softening ** 2)
        inv_d = torch.rsqrt(d2)
        inv_d3 = inv_d ** 3

        eye = torch.eye(q.shape[1], device=q.device, dtype=torch.bool).unsqueeze(0)
        inv_d3 = inv_d3.masked_fill(eye, 0.0)
        inv_d_nd = inv_d.masked_fill(eye, 0.0)

        mm = m * m.transpose(1, 2)
        f_pair = -self.G * mm.unsqueeze(-1) * dq * inv_d3.unsqueeze(-1)
        net_f = f_pair.sum(dim=2)
        pair_norm = torch.linalg.norm(f_pair, dim=-1)
        potential = -0.5 * self.G * (mm * inv_d_nd).sum(dim=(1, 2))
        return net_f, pair_norm, potential

    def hamiltonian(self, q: torch.Tensor, p: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        _, _, V = self.forces_and_potential(q, m)
        T = 0.5 * ((p ** 2).sum(dim=-1) / m.squeeze(-1)).sum(dim=-1)
        return T + V

    def _kdk(self, q: torch.Tensor, p: torch.Tensor, m: torch.Tensor, h: float):
        f, _, _ = self.forces_and_potential(q, m)
        p_half = p + 0.5 * h * f
        q_next = q + h * (p_half / m)
        f_next, pair_norm, _ = self.forces_and_potential(q_next, m)
        p_next = p_half + 0.5 * h * f_next
        return q_next, p_next, pair_norm

    def step(self, q: torch.Tensor, p: torch.Tensor, m: torch.Tensor, dt: float):
        q1, p1, _ = self._kdk(q, p, m, self.W1 * dt)
        q2, p2, _ = self._kdk(q1, p1, m, self.W0 * dt)
        return self._kdk(q2, p2, m, self.W1 * dt)

    def rk4_step(self, q: torch.Tensor, p: torch.Tensor, m: torch.Tensor, dt: float):
        def deriv(qc, pc):
            f, _, _ = self.forces_and_potential(qc, m)
            return pc / m, f

        dq1, dp1 = deriv(q, p)
        dq2, dp2 = deriv(q + 0.5 * dt * dq1, p + 0.5 * dt * dp1)
        dq3, dp3 = deriv(q + 0.5 * dt * dq2, p + 0.5 * dt * dp2)
        dq4, dp4 = deriv(q + dt * dq3, p + dt * dp3)
        qn = q + (dt / 6.0) * (dq1 + 2 * dq2 + 2 * dq3 + dq4)
        pn = p + (dt / 6.0) * (dp1 + 2 * dp2 + 2 * dp3 + dp4)
        return qn, pn


# -----------------------------------------------------------------------------
# Section 5.2: Local Cayley Symplectic Coupling Layer (Proposition 1)
# -----------------------------------------------------------------------------
class CayleySymplecticCoupling(nn.Module):
    def __init__(self, d: int, norm_clip: float = 0.5):
        super().__init__()
        assert d % 2 == 0, "d must be even for Sp(2m, R)."
        self.d = d
        self.m = d // 2
        self.norm_clip = norm_clip
        self.A = nn.Parameter(torch.randn(d, d) * 0.03)

        omega = torch.zeros(d, d)
        omega[: self.m, self.m :] = torch.eye(self.m)
        omega[self.m :, : self.m] = -torch.eye(self.m)
        self.register_buffer("omega", omega)
        self.register_buffer("eye", torch.eye(d))

    def get_matrix(self) -> torch.Tensor:
        S = 0.5 * (self.A + self.A.transpose(0, 1))
        s_norm = torch.linalg.norm(S, ord="fro")
        if s_norm > self.norm_clip:
            S = S * (self.norm_clip / (s_norm + 1e-8))
        X = self.omega @ S
        return torch.linalg.solve(self.eye - X, self.eye + X)

    @torch.no_grad()
    def symplectic_defect(self) -> Tuple[float, float]:
        M = self.get_matrix()
        defect = torch.max(torch.abs(M.T @ self.omega @ M - self.omega)).item()
        det_val = torch.linalg.det(M).item()
        return defect, det_val

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h @ self.get_matrix().T


# -----------------------------------------------------------------------------
# Section 5.3: Sparse Top-k Force-Biased Attention with QK-Normalization
# -----------------------------------------------------------------------------
class SparseForceBiasedAttention(nn.Module):
    def __init__(
        self,
        d: int,
        n_heads: int = 4,
        top_k: int = 32,
        use_force_bias: bool = True,
        use_qk_norm: bool = True,
    ):
        super().__init__()
        assert d % n_heads == 0
        self.d = d
        self.n_heads = n_heads
        self.d_h = d // n_heads
        self.top_k = top_k
        self.use_force_bias = use_force_bias
        self.use_qk_norm = use_qk_norm

        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

        self.q_ln = nn.LayerNorm(self.d_h)
        self.k_ln = nn.LayerNorm(self.d_h)
        self.v_ln = nn.LayerNorm(self.d_h)  # Used only when use_qk_norm=False (ablation)

        self.lam = nn.Parameter(torch.tensor(0.5))
        self.gamma = nn.Parameter(torch.ones(n_heads))
        self.alpha_res = nn.Parameter(torch.tensor(0.5))

    def forward(
        self, h: torch.Tensor, nbr_idx: torch.Tensor, nbr_force_norm: torch.Tensor
    ) -> torch.Tensor:
        B, N, _ = h.shape
        idx_long = nbr_idx.long()

        Q = self.q_proj(h).view(B, N, self.n_heads, self.d_h)
        K_all = self.k_proj(h).view(B, N, self.n_heads, self.d_h)
        V_all = self.v_proj(h).view(B, N, self.n_heads, self.d_h)

        if self.use_qk_norm:
            Q = self.q_ln(Q)
            K_all = self.k_ln(K_all)
        else:
            V_all = self.v_ln(V_all)

        b_idx = torch.arange(B, device=h.device)[:, None, None]
        K_nbr = K_all[b_idx, idx_long].permute(0, 1, 3, 2, 4)  # [B, N, H, k, d_h]
        V_nbr = V_all[b_idx, idx_long].permute(0, 1, 3, 2, 4)

        logits = (Q.unsqueeze(3) * K_nbr).sum(dim=-1) / math.sqrt(self.d_h)
        if self.use_force_bias:
            bias = (
                self.lam
                * self.gamma.view(1, 1, self.n_heads, 1)
                * torch.log1p(nbr_force_norm.unsqueeze(2))
            )
            logits = logits + bias

        attn = F.softmax(logits, dim=-1)
        agg = (attn.unsqueeze(-1) * V_nbr).sum(dim=-2).reshape(B, N, self.d)
        return h + self.alpha_res * self.o_proj(agg)


# -----------------------------------------------------------------------------
# Section 5: Physical Projection Encoder (Leakage-Free — No Hand-Crafted Moments)
# -----------------------------------------------------------------------------
class PhysicalProjectionEncoder(nn.Module):
    def __init__(
        self,
        d: int = 256,
        n_slots: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        top_k: int = 32,
        use_cayley: bool = True,
        use_force_bias: bool = True,
        use_qk_norm: bool = True,
    ):
        super().__init__()
        self.d = d
        self.n_slots = n_slots
        self.top_k = top_k
        self.use_cayley = use_cayley

        self.phi_q = nn.Sequential(nn.Linear(3, d // 2), nn.GELU(), nn.Linear(d // 2, d // 2))
        self.phi_p = nn.Sequential(nn.Linear(3, d // 2), nn.GELU(), nn.Linear(d // 2, d // 2))
        self.cayley = CayleySymplecticCoupling(d=d) if use_cayley else nn.Linear(d, d, bias=False)

        self.attn_layers = nn.ModuleList([
            SparseForceBiasedAttention(
                d=d,
                n_heads=n_heads,
                top_k=top_k,
                use_force_bias=use_force_bias,
                use_qk_norm=use_qk_norm,
            )
            for _ in range(n_layers)
        ])
        self.slot_queries = nn.Parameter(torch.randn(1, n_slots, d) * (1.0 / math.sqrt(d)))
        self.slot_k = nn.Linear(d, d, bias=False)
        self.slot_v = nn.Linear(d, d, bias=False)

    def forward(
        self,
        S_t: torch.Tensor,
        nbr_idx: torch.Tensor,
        nbr_force_norm: torch.Tensor,
    ) -> torch.Tensor:
        q, p = S_t[:, :, :3], S_t[:, :, 3:]
        q_c = q - q.mean(dim=1, keepdim=True)
        h = torch.cat([self.phi_q(q_c), self.phi_p(p)], dim=-1)
        h = self.cayley(h)
        for layer in self.attn_layers:
            h = layer(h, nbr_idx, nbr_force_norm)

        B = S_t.shape[0]
        U = self.slot_queries.expand(B, -1, -1)
        attn = F.softmax((U @ self.slot_k(h).transpose(-1, -2)) / math.sqrt(self.d), dim=-1)
        return attn @ self.slot_v(h)


# -----------------------------------------------------------------------------
# Section 9.1 & 9.2: EGNN Encoder (N-Body) & Articulated Encoder (MuJoCo v5)
# -----------------------------------------------------------------------------
class EGNNPhysicsEncoder(nn.Module):
    """E(3)-invariant message-passing encoder producing K latent slots (Tables 4 & 5)."""
    def __init__(self, d: int = 64, n_slots: int = 8):
        super().__init__()
        self.d = d
        self.emb = nn.Linear(4, d)
        self.edge_mlp = nn.Sequential(nn.Linear(2 * d + 1, d), nn.SiLU(), nn.Linear(d, d))
        self.node_mlp = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, d))
        self.slot_queries = nn.Parameter(torch.randn(1, n_slots, d) * 0.05)

    def forward(self, S_t: torch.Tensor, pair_force_norm: torch.Tensor) -> torch.Tensor:
        q, p = S_t[:, :, :3], S_t[:, :, 3:]
        q_c = q - q.mean(dim=1, keepdim=True)
        feat = torch.stack([
            torch.linalg.norm(q_c, dim=-1),
            torch.linalg.norm(p, dim=-1),
            (q_c * p).sum(dim=-1),
            torch.log1p(pair_force_norm).mean(dim=-1),
        ], dim=-1)
        h = self.emb(feat)
        d2 = torch.cdist(q_c, q_c).pow(2).unsqueeze(-1)
        B, N, D = h.shape
        hi = h.unsqueeze(2).expand(B, N, N, D)
        hj = h.unsqueeze(1).expand(B, N, N, D)
        m_ij = self.edge_mlp(torch.cat([hi, hj, d2], dim=-1))
        h = h + self.node_mlp(torch.cat([h, m_ij.mean(dim=2)], dim=-1))
        U = self.slot_queries.expand(B, -1, -1)
        return F.softmax((U @ h.transpose(-1, -2)) / math.sqrt(D), dim=-1) @ h


class ArticulatedCayleyEncoder(nn.Module):
    """Generalized-coordinate encoder for articulated MuJoCo states (Table 5)."""
    def __init__(self, in_dim: int, d: int = 64, n_slots: int = 8):
        super().__init__()
        self.n_slots = n_slots
        self.d = d
        self.in_proj = nn.Sequential(nn.Linear(in_dim, d), nn.GELU(), nn.Linear(d, d))
        self.cayley = CayleySymplecticCoupling(d=d)
        self.slot_proj = nn.Linear(d, n_slots * d)

    def forward(self, x: torch.Tensor, _unused: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.cayley(self.in_proj(x))
        return self.slot_proj(h).view(x.shape[0], self.n_slots, self.d)


# -----------------------------------------------------------------------------
# Section 6: Axis 3 — Layer-Wise Physics KV-Prefix Injection under GQA
# -----------------------------------------------------------------------------
class LayerWiseGQAKVInjector(nn.Module):
    def __init__(
        self,
        n_layers: int = 24,
        d_in: int = 64,
        h_q: int = 14,
        h_kv: int = 2,
        d_h: int = 64,
        alpha_init: float = 2.5,
        eta_init: float = -2.0,
    ):
        super().__init__()
        assert h_q % h_kv == 0
        self.n_layers = n_layers
        self.h_q = h_q
        self.h_kv = h_kv
        self.d_h = d_h
        self.n_rep = h_q // h_kv

        self.tau_phys = nn.Parameter(torch.randn(1, 1, d_in) * 0.02)
        self.to_k = nn.ModuleList([nn.Linear(d_in, h_kv * d_h, bias=False) for _ in range(n_layers)])
        self.to_v = nn.ModuleList([nn.Linear(d_in, h_kv * d_h, bias=False) for _ in range(n_layers)])
        self.k_ln = nn.ModuleList([nn.LayerNorm(d_h) for _ in range(n_layers)])
        self.alpha_k = nn.ParameterList([
            nn.Parameter(torch.full((1, h_kv, 1, d_h), alpha_init)) for _ in range(n_layers)
        ])
        self.eta = nn.ParameterList([nn.Parameter(torch.tensor(eta_init)) for _ in range(n_layers)])

    @staticmethod
    def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
        if n_rep == 1:
            return x
        return x.repeat_interleave(n_rep, dim=1)

    def project_layer(
        self, Z_t: torch.Tensor, layer_idx: int, dtype: Optional[torch.dtype] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, K, _ = Z_t.shape
        z_mod = Z_t + self.tau_phys
        k_raw = self.to_k[layer_idx](z_mod).view(B, K, self.h_kv, self.d_h).transpose(1, 2)
        v_raw = self.to_v[layer_idx](z_mod).view(B, K, self.h_kv, self.d_h).transpose(1, 2)
        k_p = self.alpha_k[layer_idx] * self.k_ln[layer_idx](k_raw)
        v_p = torch.sigmoid(self.eta[layer_idx]) * v_raw
        if dtype is not None:
            k_p, v_p = k_p.to(dtype), v_p.to(dtype)
        return k_p, v_p

    def project_all_layers(
        self, Z_t: torch.Tensor, dtype: Optional[torch.dtype] = None
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        return [self.project_layer(Z_t, l, dtype=dtype) for l in range(self.n_layers)]

    def refresh_prefix(
        self, Z_t: torch.Tensor, k_cache: List[torch.Tensor], v_cache: List[torch.Tensor]
    ) -> None:
        """Amortized O(K) mid-generation KV-cache prefix overwrite (Section 6.5)."""
        K = Z_t.shape[1]
        for l in range(self.n_layers):
            kp, vp = self.project_layer(Z_t, l, dtype=k_cache[l].dtype)
            k_cache[l][:, :, :K, :] = kp
            v_cache[l][:, :, :K, :] = vp

    @staticmethod
    def build_attention_mask(
        batch_size: int,
        n_slots: int,
        text_len: int,
        device: torch.device,
        physics_active: bool = True,
    ) -> torch.Tensor:
        """Exact language preservation rule (Section 6.5 & Table 10): mask[:, :K] = 0 on text-only turns."""
        mask = torch.ones((batch_size, n_slots + text_len), dtype=torch.long, device=device)
        if not physics_active:
            mask[:, :n_slots] = 0
        return mask


# -----------------------------------------------------------------------------
# Section 7: Five-Term Composite Objective (Dimensionally Consistent Eq. 7-11)
# -----------------------------------------------------------------------------
class CMPCompositeLoss(nn.Module):
    def __init__(
        self,
        lam_task: float = 1.0,
        lam_hc: float = 0.05,
        lam_inv: float = 0.05,
        lam_contrast: float = 0.05,
        lam_slot: float = 0.05,
        temperature: float = 0.1,
    ):
        super().__init__()
        self.lam_task = lam_task
        self.lam_hc = lam_hc
        self.lam_inv = lam_inv
        self.lam_contrast = lam_contrast
        self.lam_slot = lam_slot
        self.tau = temperature
        self.alpha_H = nn.Parameter(torch.tensor(1.0))

    @staticmethod
    def random_so3(batch_size: int, device: torch.device) -> torch.Tensor:
        Q, R = torch.linalg.qr(torch.randn(batch_size, 3, 3, device=device))
        d = torch.diagonal(R, dim1=-2, dim2=-1).sign()
        Q = Q * d.unsqueeze(-2)
        det = torch.linalg.det(Q)
        Q[det < 0, :, 0] *= -1.0
        return Q

    def forward(
        self,
        l_task: torch.Tensor,
        Z_t: torch.Tensor,
        Z_next: torch.Tensor,
        Z_rot: torch.Tensor,
        delta_H: torch.Tensor,
        H0_abs: torch.Tensor,
    ) -> torch.Tensor:
        # Eq. (10): Dimensionally consistent Hamiltonian Consistency loss
        l_cont = F.mse_loss(Z_next, Z_t)
        dn = (Z_next ** 2).mean(dim=(1, 2)) - (Z_t ** 2).mean(dim=(1, 2))
        rel_dH = delta_H / (H0_abs + 1e-8)
        l_energy = ((self.alpha_H * dn - rel_dH) ** 2).mean()
        l_hc = l_cont + l_energy

        # Eq. (8): SO(3) rotation invariance
        l_inv = F.mse_loss(Z_rot, Z_t)

        # Eq. (9): Temporal InfoNCE
        za = F.normalize(Z_t.mean(dim=1), dim=-1)
        zp = F.normalize(Z_next.mean(dim=1), dim=-1)
        labels = torch.arange(Z_t.shape[0], device=Z_t.device)
        l_contrast = F.cross_entropy((za @ zp.T) / self.tau, labels)

        # Eq. (11): Temporal slot cosine alignment
        l_slot = (1.0 - F.cosine_similarity(Z_t, Z_next, dim=-1).mean(dim=-1)).mean()

        return (
            self.lam_task * l_task
            + self.lam_hc * l_hc
            + self.lam_inv * l_inv
            + self.lam_contrast * l_contrast
            + self.lam_slot * l_slot
        )

