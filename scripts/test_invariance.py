"""Verify exact E(3) invariance of SE-PPE and SparseEGNN under random rotations and translations."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from cmp.se_ppe import SEPPEEncoder
from cmp.baselines import SparseEGNNEncoder
from cmp.yoshida import gravitational_forces


def random_o3(dtype: torch.dtype) -> torch.Tensor:
    q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=dtype))
    return q


def run_check(dtype: torch.dtype):
    torch.manual_seed(0)
    bsz, n_bodies = 4, 32
    q = torch.randn(bsz, n_bodies, 3, dtype=dtype)
    p = torch.randn(bsz, n_bodies, 3, dtype=dtype)
    m = torch.ones(bsz, n_bodies, 1, dtype=dtype)

    _, f_orig = gravitational_forces(q, m)
    rot = random_o3(dtype)
    shift = torch.randn(1, 1, 3, dtype=dtype) * 5.0
    q_rot = q @ rot.T + shift
    p_rot = p @ rot.T
    _, f_rot = gravitational_forces(q_rot, m)

    s_orig = torch.cat([q, p], dim=-1)
    s_rot = torch.cat([q_rot, p_rot], dim=-1)

    for name, mod in [
        ("SE-PPE (Multi-Head)", SEPPEEncoder(d=64, num_slots=8, k_neighbors=16, num_heads=4)),
        ("SparseEGNN (k=16)", SparseEGNNEncoder(d=64, num_slots=8, k_neighbors=16)),
    ]:
        mod = mod.to(dtype=dtype).eval()
        with torch.no_grad():
            z1 = mod(s_orig, f_orig)
            z2 = mod(s_rot, f_rot)
            err = (z1 - z2).abs().max().item()
        print(f"  [{str(dtype):13s}] {name:20s} max |Z(Rq+b, Rp) - Z(q, p)| = {err:.2e}")


if __name__ == "__main__":
    print("E(3) Invariance Audit:")
    run_check(torch.float32)
    run_check(torch.float64)
  
