import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SparseEGNNLayer(nn.Module):
    """E(n)-Equivariant Graph Neural Network layer restricted to sparse top-k edges."""

    def __init__(self, d: int):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * d + 3, d), nn.SiLU(), nn.Linear(d, d), nn.SiLU()
        )
        self.coord_mlp = nn.Sequential(
            nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1, bias=False)
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, d)
        )
        nn.init.xavier_uniform_(self.coord_mlp[-1].weight, gain=1e-3)

    def forward(
        self,
        h: torch.Tensor,
        x: torch.Tensor,
        p: torch.Tensor,
        nbr_idx: torch.Tensor,
        nbr_force_mag: torch.Tensor,
    ):
        bsz = h.shape[0]
        batch_idx = torch.arange(bsz, device=h.device)[:, None, None]
        idx = nbr_idx.long()

        x_nbr = x[batch_idx, idx]
        p_nbr = p[batch_idx, idx]
        h_nbr = h[batch_idx, idx]

        diff_x = x.unsqueeze(2) - x_nbr
        dist2 = (diff_x * diff_x).sum(dim=-1, keepdim=True)
        dp2 = ((p.unsqueeze(2) - p_nbr) ** 2).sum(dim=-1, keepdim=True)

        edge_in = torch.cat([
            h.unsqueeze(2).expand_as(h_nbr),
            h_nbr,
            dist2,
            dp2,
            torch.log1p(nbr_force_mag).unsqueeze(-1),
        ], dim=-1)
        m_ij = self.edge_mlp(edge_in)

        # Equivariant coordinate update (normalized by distance for stability)
        trans = diff_x * (self.coord_mlp(m_ij) / (torch.sqrt(dist2 + 1e-6) + 1.0))
        x_out = x + trans.mean(dim=2)

        agg = m_ij.mean(dim=2)
        h_out = h + self.node_mlp(torch.cat([h, agg], dim=-1))
        return h_out, x_out


class SparseEGNNEncoder(nn.Module):
    """Sparse top-k EGNN baseline with matched slot readout for fair SE-PPE comparison."""

    def __init__(self, d: int = 128, num_slots: int = 64, k_neighbors: int = 32, num_layers: int = 2):
        super().__init__()
        self.d = d
        self.num_slots = num_slots
        self.k_neighbors = k_neighbors

        self.in_mlp = nn.Sequential(nn.Linear(4, d), nn.SiLU(), nn.Linear(d, d))
        self.layers = nn.ModuleList([SparseEGNNLayer(d) for _ in range(num_layers)])
        self.slot_queries = nn.Parameter(torch.randn(1, num_slots, d) * 0.05)

    def forward_sparse(
        self,
        state: torch.Tensor,
        nbr_idx: torch.Tensor,
        nbr_force_mag: torch.Tensor,
    ) -> torch.Tensor:
        bsz = state.shape[0]
        q, p = state[:, :, :3], state[:, :, 3:]
        q_c = q - q.mean(dim=1, keepdim=True)

        feats = torch.cat([
            torch.linalg.norm(q_c, dim=-1, keepdim=True),
            torch.log1p(nbr_force_mag).mean(dim=-1, keepdim=True),
            torch.linalg.norm(p, dim=-1, keepdim=True),
            (q_c * p).sum(dim=-1, keepdim=True),
        ], dim=-1)
        h = self.in_mlp(feats)
        x = q_c
        for layer in self.layers:
            h, x = layer(h, x, p, nbr_idx, nbr_force_mag)

        u = self.slot_queries.expand(bsz, -1, -1)
        w = F.softmax((u @ h.transpose(-1, -2)) / math.sqrt(self.d), dim=-1)
        return w @ h

    def forward(self, state: torch.Tensor, pair_force_mag: torch.Tensor) -> torch.Tensor:
        k = min(self.k_neighbors, state.shape[1])
        f_vals, idx = torch.topk(pair_force_mag, k=k, dim=-1)
        return self.forward_sparse(state, idx, f_vals)
      
