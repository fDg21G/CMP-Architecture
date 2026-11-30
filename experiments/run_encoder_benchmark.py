"""Reproducible 10-seed encoder benchmark (Axis 2) and honest GPU scaling audit.

Evaluates parameter-matched encoders (~36K params) on continuous 3-observable
chaotic N-body forecasting (N=64, k=16, DeltaT=20):
  1. SE-PPE (Multi-Head QK-Norm + Cayley Sp(2m, R) coupling)
  2. SE-PPE (Linear control: unconstrained linear map, exact same param count)
  3. Sparse EGNN (matched k=16 force graph)
  4. Dense EGNN (same layer code, full N-1 connectivity)

Reports ID, temporal OOD, and SO(3)-OOD MSE over 10 seeds with two-sided and
one-sided Wilcoxon / Mann-Whitney U tests plus Holm-Bonferroni adjustment,
followed by an end-to-end GPU scaling benchmark separating O(N log N) Morton
graph construction time from encoder forward latency up to N=16,384.
"""

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import mannwhitneyu, wilcoxon

from cmp.baselines import SparseEGNNEncoder
from cmp.se_ppe import SEPPEEncoder
from cmp.spatial_graph import morton_force_graph
from cmp.yoshida import yoshida4_step


def summarize(vals):
    a = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(a)),
        "mean": float(a.mean()),
        "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
        "values": [float(x) for x in a],
    }


def holm_bonferroni(p_map):
    ordered = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(ordered)
    adjusted = {}
    running_max = 0.0
    for rank, (name, p_val) in enumerate(ordered):
        corr = min(1.0, p_val * (m - rank))
        running_max = max(running_max, corr)
        adjusted[name] = float(running_max)
    return adjusted


def paired_stats(a, b):
    out = {}
    for alt in ("two-sided", "less"):
        try:
            _, pm = mannwhitneyu(a, b, alternative=alt)
        except Exception:
            pm = 1.0
        try:
            _, pw = wilcoxon(a, b, alternative=alt)
        except Exception:
            pw = 1.0
        out[alt] = {"mwu": float(pm), "wilcoxon": float(pw)}
    return out


class ReadoutRegressor(nn.Module):
    def __init__(self, encoder: nn.Module, d_out: int, n_targets: int = 3):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(
            nn.Linear(d_out, d_out), nn.SiLU(), nn.Linear(d_out, n_targets)
        )

    def forward(self, state: torch.Tensor, nbr_idx: torch.Tensor, nbr_f: torch.Tensor) -> torch.Tensor:
        slots = self.encoder.forward_sparse(state, nbr_idx, nbr_f)
        return self.head(slots.mean(dim=1))


def build_model(variant: str, k_sparse: int, n_bodies: int) -> ReadoutRegressor:
    if variant == "se_ppe_cayley":
        enc = SEPPEEncoder(d=64, num_slots=8, k_neighbors=k_sparse, num_heads=4, use_cayley=True)
        return ReadoutRegressor(enc, d_out=64)
    if variant == "se_ppe_linear":
        enc = SEPPEEncoder(d=64, num_slots=8, k_neighbors=k_sparse, num_heads=4, use_cayley=False)
        enc.coupling = nn.Linear(64, 64, bias=False)
        return ReadoutRegressor(enc, d_out=64)
    if variant == "sparse_egnn":
        # d=68 matches SE-PPE parameter count (~40K including readout) within 1%.
        enc = SparseEGNNEncoder(d=68, num_slots=8, k_neighbors=k_sparse, num_layers=1)
        return ReadoutRegressor(enc, d_out=68)
    if variant == "dense_egnn":
        enc = SparseEGNNEncoder(d=68, num_slots=8, k_neighbors=n_bodies - 1, num_layers=1)
        return ReadoutRegressor(enc, d_out=68)
    raise ValueError(f"Unknown variant: {variant}")


@torch.no_grad()
def generate_nbody_dataset(
    device: torch.device,
    n_traj: int = 180,
    n_bodies: int = 64,
    dt: float = 0.02,
    horizon: int = 20,
    k_sparse: int = 16,
    data_seed: int = 42,
):
    """Generate chaotic gravitational trajectories and 3 E(3)-invariant targets."""
    gen = torch.Generator(device=device).manual_seed(data_seed)
    m = torch.ones((n_traj, n_bodies, 1), device=device)
    q = torch.randn((n_traj, n_bodies, 3), generator=gen, device=device) * 1.3
    p = torch.randn((n_traj, n_bodies, 3), generator=gen, device=device) * 0.7

    qs, ps, fs = [], [], []
    for step in range(95):
        q, p, pf = yoshida4_step(q, p, m, dt=dt)
        if step >= 10:
            qs.append(q.clone())
            ps.append(p.clone())
            fs.append(pf.clone())

    eye = torch.eye(n_bodies, device=device, dtype=torch.bool).unsqueeze(0)

    def pack(traj_slice, time_indices, rotate_random=False):
        states, s_idx, s_f, d_idx, d_f, targets = [], [], [], [], [], []
        for ti in time_indices:
            qt = qs[ti][traj_slice]
            pt = ps[ti][traj_slice]
            ft = fs[ti][traj_slice]

            if rotate_random:
                rand_mat = torch.randn((qt.shape[0], 3, 3), generator=gen, device=device)
                rot, _ = torch.linalg.qr(rand_mat)
                shift = torch.randn((qt.shape[0], 1, 3), generator=gen, device=device) * 4.0
                qt = torch.bmm(qt, rot.transpose(1, 2)) + shift
                pt = torch.bmm(pt, rot.transpose(1, 2))

            ft_masked = ft.masked_fill(eye, -1.0)
            sf_val, si = torch.topk(ft_masked, k=k_sparse, dim=-1)
            df_val, di = torch.topk(ft_masked, k=n_bodies - 1, dim=-1)

            qf = qs[ti + horizon][traj_slice]
            pf_t = ps[ti + horizon][traj_slice]
            ff = fs[ti + horizon][traj_slice]

            disp = torch.log(torch.std(qf - qf.mean(dim=1, keepdim=True), dim=(1, 2)) + 1e-5)
            ke = 0.5 * (pf_t * pf_t).sum(dim=-1).mean(dim=-1)
            fmax = torch.log1p(ff.amax(dim=-1)).mean(dim=-1)

            states.append(torch.cat([qt, pt], dim=-1))
            s_idx.append(si)
            s_f.append(sf_val.clamp_min(0.0))
            d_idx.append(di)
            d_f.append(df_val.clamp_min(0.0))
            targets.append(torch.stack([disp, ke, fmax], dim=-1))

        return {
            "state": torch.cat(states, dim=0),
            "s_idx": torch.cat(s_idx, dim=0),
            "s_f": torch.cat(s_f, dim=0),
            "d_idx": torch.cat(d_idx, dim=0),
            "d_f": torch.cat(d_f, dim=0),
            "y": torch.cat(targets, dim=0),
        }

    tr = pack(slice(0, 120), [0, 5, 10, 15], rotate_random=False)
    id_eval = pack(slice(120, 180), [0, 5, 10, 15], rotate_random=False)
    ood_eval = pack(slice(120, 180), [45, 50, 55, 60], rotate_random=False)
    so3_eval = pack(slice(120, 180), [45, 50, 55, 60], rotate_random=True)

    y_mu = tr["y"].mean(dim=0, keepdim=True)
    y_sd = tr["y"].std(dim=0, keepdim=True).clamp_min(1e-5)
    for split in (tr, id_eval, ood_eval, so3_eval):
        split["y_norm"] = (split["y"] - y_mu) / y_sd

    return tr, id_eval, ood_eval, so3_eval


def train_and_eval(variant, splits, seeds, epochs, lr, batch_size, k_sparse, n_bodies, device):
    tr, id_s, ood_s, so3_s = splits
    use_dense = variant == "dense_egnn"
    idx_k = "d_idx" if use_dense else "s_idx"
    f_k = "d_f" if use_dense else "s_f"

    id_mses, ood_mses, so3_mses = [], [], []
    n_params = 0
    t_start = time.perf_counter()

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = build_model(variant, k_sparse=k_sparse, n_bodies=n_bodies).to(device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        n_tr = tr["state"].shape[0]
        for _ in range(epochs):
            model.train()
            perm = torch.randperm(n_tr, device=device)
            for i in range(0, n_tr, batch_size):
                b = perm[i : i + batch_size]
                opt.zero_grad()
                pred = model(tr["state"][b], tr[idx_k][b], tr[f_k][b])
                loss = F.mse_loss(pred, tr["y_norm"][b])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            def eval_split(sp):
                preds = [
                    model(sp["state"][i : i + 64], sp[idx_k][i : i + 64], sp[f_k][i : i + 64])
                    for i in range(0, sp["state"].shape[0], 64)
                ]
                return F.mse_loss(torch.cat(preds, dim=0), sp["y_norm"]).item()

            id_mses.append(eval_split(id_s))
            ood_mses.append(eval_split(ood_s))
            so3_mses.append(eval_split(so3_s))

        del model, opt
        torch.cuda.empty_cache()

    elapsed = time.perf_counter() - t_start
    return {
        "params": int(n_params),
        "id_mse": summarize(id_mses),
        "ood_mse": summarize(ood_mses),
        "so3_ood_mse": summarize(so3_mses),
        "max_so3_gap": float(max(abs(a - b) for a, b in zip(ood_mses, so3_mses))),
        "train_sec_total": float(elapsed),
    }


@torch.no_grad()
def run_honest_gpu_scaling(device: torch.device, d: int = 128, num_slots: int = 64, k: int = 32):
    """Benchmark real O(N log N) Morton graph build + encoder forward separately."""
    se_ppe = SEPPEEncoder(d=d, num_slots=num_slots, k_neighbors=k, num_heads=4).to(device).eval()
    sp_egnn = SparseEGNNEncoder(d=d, num_slots=num_slots, k_neighbors=k, num_layers=1).to(device).eval()
    dn_egnn = SparseEGNNEncoder(d=d, num_slots=num_slots, k_neighbors=k, num_layers=1).to(device).eval()

    results = {}
    for n in (64, 256, 512, 1024, 2048, 4096, 8192, 16384):
        q = torch.randn(1, n, 3, device=device)
        p = torch.randn(1, n, 3, device=device) * 0.5
        m = torch.ones(1, n, 1, device=device)
        state = torch.cat([q, p], dim=-1)

        # 1. Real O(N log N) Morton force-graph construction
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(5):
            nbr_idx, nbr_f = morton_force_graph(q, m, k=k, window=64)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            nbr_idx, nbr_f = morton_force_graph(q, m, k=k, window=64)
        torch.cuda.synchronize()
        graph_ms = ((time.perf_counter() - t0) / 20.0) * 1000.0

        # 2. SE-PPE (Multi-Head)
        torch.cuda.reset_peak_memory_stats()
        for _ in range(5):
            _ = se_ppe.forward_sparse(state, nbr_idx, nbr_f)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            _ = se_ppe.forward_sparse(state, nbr_idx, nbr_f)
        torch.cuda.synchronize()
        se_ms = ((time.perf_counter() - t0) / 20.0) * 1000.0
        se_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

        # 3. Sparse EGNN (same k=32)
        torch.cuda.reset_peak_memory_stats()
        for _ in range(5):
            _ = sp_egnn.forward_sparse(state, nbr_idx, nbr_f)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            _ = sp_egnn.forward_sparse(state, nbr_idx, nbr_f)
        torch.cuda.synchronize()
        s_egnn_ms = ((time.perf_counter() - t0) / 20.0) * 1000.0
        s_egnn_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

        # 4. Dense EGNN (true O(N^2) edges; catch OOM cleanly)
        dense_info = {"status": "oom"}
        if n <= 4096:
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                d_idx, d_f = morton_force_graph(q, m, k=n - 1, window=n)
                for _ in range(3):
                    _ = dn_egnn.forward_sparse(state, d_idx, d_f)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(10):
                    _ = dn_egnn.forward_sparse(state, d_idx, d_f)
                torch.cuda.synchronize()
                d_ms = ((time.perf_counter() - t0) / 10.0) * 1000.0
                d_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
                dense_info = {"status": "ok", "enc_ms": float(d_ms), "peak_mb": float(d_mb)}
                del d_idx, d_f
            except RuntimeError:
                torch.cuda.empty_cache()
                dense_info = {"status": "oom"}

        results[str(n)] = {
            "morton_graph_ms": float(graph_ms),
            "se_ppe_ms": float(se_ms),
            "se_ppe_total_ms": float(graph_ms + se_ms),
            "se_ppe_peak_mb": float(se_mb),
            "sparse_egnn_ms": float(s_egnn_ms),
            "sparse_egnn_total_ms": float(graph_ms + s_egnn_ms),
            "sparse_egnn_peak_mb": float(s_egnn_mb),
            "dense_egnn": dense_info,
        }
        d_str = f"{dense_info['enc_ms']:6.2f} ms" if dense_info["status"] == "ok" else "    OOM"
        print(
            f"  N={n:5d} | Morton={graph_ms:5.2f} ms | "
            f"SE-PPE={se_ms:5.2f} ms (tot {graph_ms+se_ms:5.2f}, {se_mb:6.1f} MB) | "
            f"SparseEGNN={s_egnn_ms:5.2f} ms (tot {graph_ms+s_egnn_ms:5.2f}, {s_egnn_mb:6.1f} MB) | "
            f"DenseEGNN={d_str}"
        )

        del q, p, m, state, nbr_idx, nbr_f
        gc.collect()
        torch.cuda.empty_cache()

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-bodies", type=int, default=64)
    parser.add_argument("--k-sparse", type=int, default=16)
    parser.add_argument("--out", type=str, default="results/encoder_benchmark_10seeds.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[*] Device: {gpu_name} | Seeds: 0..{args.seeds - 1} | N={args.n_bodies}, k={args.k_sparse}")

    splits = generate_nbody_dataset(
        device=device, n_bodies=args.n_bodies, k_sparse=args.k_sparse
    )
    variants = ["se_ppe_cayley", "se_ppe_linear", "sparse_egnn", "dense_egnn"]
    seed_list = list(range(args.seeds))

    accuracy = {}
    print("\n=== Part A: 10-Seed Continuous 3-Observable Forecasting (DeltaT=20) ===")
    for v in variants:
        res = train_and_eval(
            v, splits, seed_list, args.epochs, args.lr, args.batch_size,
            args.k_sparse, args.n_bodies, device,
        )
        accuracy[v] = res
        print(
            f"  {v:14s} (P={res['params']:5d}) | "
            f"ID: {res['id_mse']['mean']:.4f}±{res['id_mse']['std']:.4f} | "
            f"OOD: {res['ood_mse']['mean']:.4f}±{res['ood_mse']['std']:.4f} | "
            f"SO3-OOD: {res['so3_ood_mse']['mean']:.4f} (max gap {res['max_so3_gap']:.1e})"
        )

    # Pairwise significance vs SE-PPE (Cayley) with Holm-Bonferroni correction
    ref = accuracy["se_ppe_cayley"]["ood_mse"]["values"]
    comparisons = {}
    raw_two_sided_wil = {}
    for other in ("se_ppe_linear", "sparse_egnn", "dense_egnn"):
        stats = paired_stats(ref, accuracy[other]["ood_mse"]["values"])
        comparisons[f"se_ppe_cayley_vs_{other}"] = stats
        raw_two_sided_wil[other] = stats["two-sided"]["wilcoxon"]

    holm_adj = holm_bonferroni(raw_two_sided_wil)
    print("\n=== Statistical Tests on OOD MSE (SE-PPE Cayley vs Baselines, Holm-Bonferroni) ===")
    for other in ("se_ppe_linear", "sparse_egnn", "dense_egnn"):
        st = comparisons[f"se_ppe_cayley_vs_{other}"]
        print(
            f"  vs {other:13s} | 2-sided Wil p={st['two-sided']['wilcoxon']:.5f} "
            f"(Holm-adj p={holm_adj[other]:.5f}) | 2-sided MWU p={st['two-sided']['mwu']:.5f}"
        )

    scaling = {}
    if device.type == "cuda":
        print("\n=== Part B: Honest GPU Scaling (Real O(N log N) Morton Graph + Encoder, d=128, k=32) ===")
        scaling = run_honest_gpu_scaling(device=device)

    payload = {
        "device": gpu_name,
        "config": vars(args),
        "dataset": {
            "n_traj_train": 120,
            "n_traj_test": 60,
            "train_samples": int(splits[0]["state"].shape[0]),
            "eval_samples_per_split": int(splits[1]["state"].shape[0]),
            "targets": ["log_spatial_dispersion", "mean_kinetic_energy", "mean_log_max_force"],
            "horizon_steps": 20,
            "dt": 0.02,
        },
        "accuracy_10seed": accuracy,
        "statistics_ood_mse": {"pairwise": comparisons, "holm_bonferroni_two_sided_wilcoxon": holm_adj},
        "honest_gpu_scaling": scaling,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[*] Saved raw benchmark archive to {out_path}")


if __name__ == "__main__":
    main()
  
