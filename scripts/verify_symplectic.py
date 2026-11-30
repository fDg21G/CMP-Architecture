"""Numerical checks for Section 9.8: Yoshida-4 vs. RK4 and Cayley defect."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from cmp import CayleySymplecticCoupling, hamiltonian, rk4_step, yoshida4_step


def check_cayley(dim: int = 256, trials: int = 20):
    worst_defect = 0.0
    det_min, det_max = float("inf"), float("-inf")

    for seed in range(trials):
        torch.manual_seed(seed)
        layer = CayleySymplecticCoupling(dim)
        with torch.no_grad():
            m = layer.matrix()
            omega = layer.omega
            defect = (m.T @ omega @ m - omega).abs().max().item()
            det = torch.linalg.det(m).item()
        worst_defect = max(worst_defect, defect)
        det_min = min(det_min, det)
        det_max = max(det_max, det)

    print(f"Cayley (d={dim}, {trials} inits, float32):")
    print(f"  max ||M^T Omega M - Omega||_inf = {worst_defect:.2e}")
    print(f"  det(M) in [{det_min:.6f}, {det_max:.6f}]  (max |det-1| = {max(abs(det_min-1), abs(det_max-1)):.2e})")


def check_integrators(steps: int = 1000, dt: float = 0.01):
    torch.manual_seed(0)
    q0 = torch.randn(1, 16, 3, dtype=torch.float64) * 1.5
    p0 = torch.randn(1, 16, 3, dtype=torch.float64) * 0.5
    m = torch.ones(1, 16, 1, dtype=torch.float64)
    h0 = hamiltonian(q0, p0, m).item()

    qy, py = q0.clone(), p0.clone()
    qr, pr = q0.clone(), p0.clone()
    for _ in range(steps):
        qy, py, _ = yoshida4_step(qy, py, m, dt=dt)
        qr, pr = rk4_step(qr, pr, m, dt=dt)

    err_y = abs(hamiltonian(qy, py, m).item() - h0) / abs(h0)
    err_r = abs(hamiltonian(qr, pr, m).item() - h0) / abs(h0)
    print(f"\nEnergy drift ({steps} steps, dt={dt}, float64):")
    print(f"  Yoshida-4: {err_y:.2e}")
    print(f"  RK4:       {err_r:.2e}  ({err_r / max(err_y, 1e-18):.2f}x larger)")


if __name__ == "__main__":
    check_cayley()
    check_integrators()
  
