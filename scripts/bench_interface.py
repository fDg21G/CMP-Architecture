"""Sequential physics-to-KV interface latency benchmark (Table 8c)."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from cmp import CMPAdapter, SEPPEEncoder


def benchmark_config(name: str, adapter: CMPAdapter, hidden_size: int, device: torch.device):
    enc = SEPPEEncoder(d=128, num_slots=64, k_neighbors=32).to(device).eval()
    adapter = adapter.to(device).eval()
    routers = adapter.router_map()
    x_tok = torch.randn(1, 1, hidden_size, device=device)

    print(f"\n--- {name} ---")
    for n in (64, 512, 2048, 4096, 8192, 16384):
        state = torch.randn(1, n, 6, device=device)
        idx = torch.randint(0, n, (1, n, 32), dtype=torch.int32, device=device)
        fmag = torch.rand(1, n, 32, device=device)

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        with torch.no_grad():
            for _ in range(5):
                z = enc.forward_sparse(state, idx, fmag)
                _ = adapter.project_kv(z, dtype=torch.float16)
                _ = [F.logsigmoid(r(x_tok)) for r in routers.values()]

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(20):
                z = enc.forward_sparse(state, idx, fmag)
                _ = adapter.project_kv(z, dtype=torch.float16)
                _ = [F.logsigmoid(r(x_tok)) for r in routers.values()]
            torch.cuda.synchronize()
            e2e_ms = ((time.perf_counter() - t0) / 20.0) * 1000.0
            peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

        tag = "IN 60Hz" if e2e_ms <= 16.67 else "EXCEEDS"
        print(f"  N={n:5d} | E2E={e2e_ms:6.2f} ms ({tag}) | Peak={peak_mb:6.1f} MB")


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for latency benchmark.")
    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    benchmark_config(
        "Qwen2.5-0.5B Interface (24L, h_kv=2, d_h=64)",
        CMPAdapter(24, 896, 2, 64, d_enc=128),
        hidden_size=896,
        device=device,
    )
    benchmark_config(
        "Qwen2.5-7B Full Interface (28L, h_kv=4, d_h=128)",
        CMPAdapter(28, 3584, 4, 128, d_enc=128),
        hidden_size=3584,
        device=device,
    )
    benchmark_config(
        "Qwen2.5-7B Late-Layer Interface (14L, L14-L27)",
        CMPAdapter(28, 3584, 4, 128, d_enc=128, active_layers=range(14, 28)),
        hidden_size=3584,
        device=device,
    )


if __name__ == "__main__":
    main()
  
