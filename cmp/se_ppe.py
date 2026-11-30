import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CayleySymplecticCoupling(nn.Module):
    """Local linear coupling M = (I - X)^{-1}(I + X) in Sp(2m, R), X = Omega S."""

    def __init__(self, d: int, norm_clip: float = 0.5):
        super().__init__()
        if d % 2 != 0:
            raise ValueError(f"Embedding dimension must be even, got {d}")
        self.d = d
        self.m = d // 2
        self.norm_clip = norm_clip

        self.raw_a = nn.Parameter(torch.randn(d, d) * 0.03)
        omega = torch.zeros(d, d)
        omega[:self.m, self.m:] = torch.eye(self.m)
        omega[self.m:, :self.m] = -torch.eye(self.m)
        self.register_buffer("omega", omega)
        self.register_buffer("eye", torch.eye(d))

    def matrix(self) -> torch.Tensor:
        sym = 0.5 * (self.raw_a + self.raw_a.T)
        nrm = torch.linalg.norm(sym)
        if nrm > self.norm_clip:
            sym = sym * (self.norm_clip / (nrm + 1e-8))
        x = self.omega @ sym
        return torch.linalg.solve(self.eye - x, self.eye + x)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h @ self.matrix().T


class SEPPEEncoder(nn.Module):
    """Sparse E(3)-invariant physical projection encoder with multi-head QK-Norm attention."""

    def __init__(
        self,
        d: int = 128,
        num_slots: int = 64,
        k_neighbors: int = 32,
        num_heads: int = 4,
        use_cayley: bool = True,
    ):
        super().__init__()
        if d % num_heads != 0:
            raise ValueError(f"d={d} must be divisible by num_heads={num_heads}")
        self.d = d
        self.num_slots = num_slots
        self.k_neighbors = k_neighbors
        self.num_heads = num_heads
        self.head_dim = d // num_heads

        self.phi_q = nn.Sequential(
            nn.Linear(2, d // 2), nn.SiLU(), nn.Linear(d // 2, d // 2)
        )
        self.phi_p = nn.Sequential(
            nn.Linear(2, d // 2), nn.SiLU(), nn.Linear(d // 2, d // 2)
        )
        self.coupling = CayleySymplecticCoupling(d) if use_cayley else nn.Identity()

        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * d + 3, d), nn.SiLU(), nn.Linear(d, d)
        )
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.q_ln = nn.LayerNorm(self.head_dim)
        self.k_ln = nn.LayerNorm(self.head_dim)

        self.alpha_res = nn.Parameter(torch.tensor(0.5))
        self.slot_queries = nn.Parameter(torch.randn(1, num_slots, d) * 0.05)

    def forward_sparse(
        self,
        state: torch.Tensor,
        nbr_idx: torch.Tensor,
        nbr_force_mag: torch.Tensor,
    ) -> torch.Tensor:
        bsz, n_bodies, _ = state.shape
        k = nbr_idx.shape[-1]
        q, p = state[:, :, :3], state[:, :, 3:]
        q_c = q - q.mean(dim=1, keepdim=True)

        log_f = torch.log1p(nbr_force_mag)
        hq = self.phi_q(torch.cat([
            torch.linalg.norm(q_c, dim=-1, keepdim=True),
            log_f.mean(dim=-1, keepdim=True),
        ], dim=-1))
        hp = self.phi_p(torch.cat([
            torch.linalg.norm(p, dim=-1, keepdim=True),
            (q_c * p).sum(dim=-1, keepdim=True),
        ], dim=-1))
        h = self.coupling(torch.cat([hq, hp], dim=-1))

        batch_idx = torch.arange(bsz, device=state.device)[:, None, None]
        idx = nbr_idx.long()
        q_nbr = q_c[batch_idx, idx]
        p_nbr = p[batch_idx, idx]
        h_nbr = h[batch_idx, idx]

        dq2 = ((q_c.unsqueeze(2) - q_nbr) ** 2).sum(dim=-1, keepdim=True)
        dp2 = ((p.unsqueeze(2) - p_nbr) ** 2).sum(dim=-1, keepdim=True)
        edge_in = torch.cat([
            h.unsqueeze(2).expand_as(h_nbr),
            h_nbr,
            dq2,
            dp2,
            log_f.unsqueeze(-1),
        ], dim=-1)
        m_ij = self.edge_mlp(edge_in)

        # Multi-head QK-Normalized sparse attention; value path stays unnormalized (Eqs. 5-6).
        qn = self.q_ln(self.q_proj(h).view(bsz, n_bodies, self.num_heads, self.head_dim))
        kn = self.k_ln(self.k_proj(h_nbr).view(bsz, n_bodies, k, self.num_heads, self.head_dim))
        vn = self.v_proj(m_ij).view(bsz, n_bodies, k, self.num_heads, self.head_dim)

        scores = (qn.unsqueeze(2) * kn).sum(dim=-1) / math.sqrt(self.head_dim)
        attn = F.softmax(scores, dim=2)
        agg = (attn.unsqueeze(-1) * vn).sum(dim=2).reshape(bsz, n_bodies, self.d)
        h = h + self.alpha_res * self.o_proj(agg)

        # Multi-head Perceiver slot aggregation (permutation-invariant over bodies).
        u = self.slot_queries.expand(bsz, -1, -1).view(bsz, self.num_slots, self.num_heads, self.head_dim)
        h_heads = h.view(bsz, n_bodies, self.num_heads, self.head_dim)
        slot_scores = torch.einsum("bkhd,bnhd->bhkn", u, h_heads) / math.sqrt(self.head_dim)
        slot_w = F.softmax(slot_scores, dim=-1)
        slots = torch.einsum("bhkn,bnhd->bkhd", slot_w, h_heads).reshape(bsz, self.num_slots, self.d)
        return slots

    def forward(self, state: torch.Tensor, pair_force_mag: torch.Tensor) -> torch.Tensor:
        k = min(self.k_neighbors, state.shape[1])
        f_vals, idx = torch.topk(pair_force_mag, k=k, dim=-1)
        return self.forward_sparse(state, idx, f_vals)


class ArticulatedCayleyEncoder(nn.Module):
    """Articulated-body encoder with Cayley coupling used on MuJoCo benchmarks."""

    def __init__(self, obs_dim: int, d: int = 64, num_slots: int = 8, use_cayley: bool = True):
        super().__init__()
        self.d = d
        self.num_slots = num_slots
        self.stem = nn.Sequential(nn.Linear(obs_dim, d), nn.GELU(), nn.Linear(d, d))
        self.coupling = CayleySymplecticCoupling(d) if use_cayley else nn.Identity()
        self.to_slots = nn.Linear(d, num_slots * d)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        h = self.coupling(self.stem(obs))
        return self.to_slots(h).view(obs.shape[0], self.num_slots, self.d)
