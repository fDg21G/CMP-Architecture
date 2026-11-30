import torch


def _spread_bits_10(n: torch.Tensor) -> torch.Tensor:
    """Interleave 10-bit integers into 30-bit Morton coordinates (bit i -> 3*i)."""
    n = n & 0x3FF
    n = (n | (n << 16)) & 0x030000FF
    n = (n | (n << 8)) & 0x0300F00F
    n = (n | (n << 4)) & 0x030C30C3
    n = (n | (n << 2)) & 0x09249249
    return n


@torch.no_grad()
def morton_force_graph(
    q: torch.Tensor,
    m: torch.Tensor,
    k: int = 32,
    window: int = 64,
    G: float = 1.0,
    eps: float = 0.15,
):
    """O(N log N) GPU sparse force-graph builder via 3D Morton (Z-order) sorting.

    For small graphs (N <= window), falls back to exact all-pairs selection so
    E(3) invariance is exact. For large N, evaluates real softened Newtonian
    forces over a local Z-order window of width `window` without allocating any
    O(N^2) tensor.

    Args:
        q: (B, N, 3) body positions.
        m: (B, N, 1) body masses.
    Returns:
        nbr_idx:       (B, N, k) int64 neighbor indices (excluding self).
        nbr_force_mag: (B, N, k) float pairwise force magnitudes ||F_ij||.
    """
    bsz, n_bodies, _ = q.shape
    k_eff = min(k, n_bodies - 1)

    if n_bodies <= window:
        dq = q.unsqueeze(2) - q.unsqueeze(1)
        d2 = (dq * dq).sum(dim=-1)
        r2 = d2 + eps * eps
        dist = torch.sqrt(d2.clamp_min(1e-12))
        mm = m * m.transpose(1, 2)
        f_mag = G * mm * dist * r2.pow(-1.5)
        eye = torch.eye(n_bodies, device=q.device, dtype=torch.bool).unsqueeze(0)
        f_mag = f_mag.masked_fill(eye, -1.0)
        top_f, top_idx = torch.topk(f_mag, k=k_eff, dim=-1)
        return top_idx, top_f.clamp_min(0.0)

    q_min = q.amin(dim=1, keepdim=True)
    q_max = q.amax(dim=1, keepdim=True)
    span = (q_max - q_min).clamp_min(1e-6)
    grid = ((q - q_min) / span * 1023.0).clamp(0.0, 1023.0).to(torch.int32)

    codes = (
        (_spread_bits_10(grid[..., 0]) << 2)
        | (_spread_bits_10(grid[..., 1]) << 1)
        | _spread_bits_10(grid[..., 2])
    )
    order = torch.argsort(codes, dim=-1)
    inv_order = torch.argsort(order, dim=-1)

    b_idx = torch.arange(bsz, device=q.device)[:, None]
    q_s = q[b_idx, order]
    m_s = m[b_idx, order]

    half = max(window // 2, (k_eff + 1) // 2)
    offs = torch.cat([
        torch.arange(-half, 0, device=q.device),
        torch.arange(1, half + 1, device=q.device),
    ])
    cand_pos = (torch.arange(n_bodies, device=q.device).unsqueeze(1) + offs.unsqueeze(0)) % n_bodies

    q_cand = q_s[:, cand_pos]
    m_cand = m_s[:, cand_pos].squeeze(-1)
    dq = q_s.unsqueeze(2) - q_cand
    d2 = (dq * dq).sum(dim=-1)
    r2 = d2 + eps * eps
    dist = torch.sqrt(d2.clamp_min(1e-12))
    f_mag = G * (m_s * m_cand) * dist * r2.pow(-1.5)

    top_f, top_loc = torch.topk(f_mag, k=k_eff, dim=-1)
    cand_sorted = cand_pos.unsqueeze(0).expand(bsz, -1, -1).gather(2, top_loc)
    nbr_orig_sorted = order.gather(1, cand_sorted.reshape(bsz, -1)).reshape(bsz, n_bodies, k_eff)

    nbr_idx = nbr_orig_sorted[b_idx, inv_order]
    nbr_force_mag = top_f[b_idx, inv_order]
    return nbr_idx, nbr_force_mag
      
