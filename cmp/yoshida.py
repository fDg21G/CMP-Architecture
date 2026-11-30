import torch

# Yoshida (1990) 4th-order triple-jump weights
W1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
W0 = 1.0 - 2.0 * W1


def gravitational_forces(q: torch.Tensor, m: torch.Tensor, G: float = 1.0, eps: float = 0.15):
    dq = q.unsqueeze(2) - q.unsqueeze(1)
    r2 = (dq * dq).sum(dim=-1) + eps * eps
    inv_r3 = r2.pow(-1.5)

    n = q.shape[1]
    eye = torch.eye(n, device=q.device, dtype=torch.bool).unsqueeze(0)
    inv_r3 = inv_r3.masked_fill(eye, 0.0)

    mm = m * m.transpose(1, 2)
    f_vec = -G * mm.unsqueeze(-1) * dq * inv_r3.unsqueeze(-1)
    return f_vec.sum(dim=2), torch.linalg.norm(f_vec, dim=-1)


def hamiltonian(q: torch.Tensor, p: torch.Tensor, m: torch.Tensor, G: float = 1.0, eps: float = 0.15):
    kinetic = 0.5 * ((p * p).sum(dim=-1) / m.squeeze(-1)).sum(dim=-1)
    dq = q.unsqueeze(2) - q.unsqueeze(1)
    r = torch.sqrt((dq * dq).sum(dim=-1) + eps * eps)
    mm = m * m.transpose(1, 2)
    triu = torch.triu(torch.ones(q.shape[1], q.shape[1], device=q.device, dtype=torch.bool), diagonal=1)
    potential = -G * (mm[:, triu] / r[:, triu]).sum(dim=-1)
    return kinetic + potential


def yoshida4_step(q: torch.Tensor, p: torch.Tensor, m: torch.Tensor, dt: float = 0.02, G: float = 1.0, eps: float = 0.15):
    pair_mag = None
    for h in (W1 * dt, W0 * dt, W1 * dt):
        f, _ = gravitational_forces(q, m, G=G, eps=eps)
        p = p + 0.5 * h * f
        q = q + h * (p / m)
        f, pair_mag = gravitational_forces(q, m, G=G, eps=eps)
        p = p + 0.5 * h * f
    return q, p, pair_mag


def rk4_step(q: torch.Tensor, p: torch.Tensor, m: torch.Tensor, dt: float = 0.02, G: float = 1.0, eps: float = 0.15):
    def rhs(q_in, p_in):
        f, _ = gravitational_forces(q_in, m, G=G, eps=eps)
        return p_in / m, f

    dq1, dp1 = rhs(q, p)
    dq2, dp2 = rhs(q + 0.5 * dt * dq1, p + 0.5 * dt * dp1)
    dq3, dp3 = rhs(q + 0.5 * dt * dq2, p + 0.5 * dt * dp2)
    dq4, dp4 = rhs(q + dt * dq3, p + dt * dp3)

    q_next = q + (dt / 6.0) * (dq1 + 2.0 * dq2 + 2.0 * dq3 + dq4)
    p_next = p + (dt / 6.0) * (dp1 + 2.0 * dp2 + 2.0 * dp3 + dp4)
    return q_next, p_next
  
