import math
from typing import Dict, Iterable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_rope_inv_freq(head_dim: int, rope_theta: float, device: torch.device) -> torch.Tensor:
    idx = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
    return 1.0 / (rope_theta ** (idx / head_dim))


def apply_rope(x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    head_dim = x.shape[-1]
    half = head_dim // 2
    freqs = torch.outer(positions.float(), inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    cos = emb.cos().view(1, 1, -1, head_dim)
    sin = emb.sin().view(1, 1, -1, head_dim)
    xf = x.float()
    rotated = torch.cat([-xf[..., half:], xf[..., :half]], dim=-1)
    return (xf * cos + rotated * sin).to(x.dtype)


class CMPAdapter(nn.Module):
    """Per-layer GQA KV injector with cold-start value gating and LRP-KV routers.

    Pass `active_layers=range(num_layers // 2, num_layers)` for Depth-Selective
    Late-Layer CMP (Section 6.7).
    """

    def __init__(
        self,
        num_layers: int,
        hidden_size: int,
        num_kv_heads: int,
        head_dim: int,
        d_enc: int = 64,
        active_layers: Optional[Iterable[int]] = None,
        use_router: bool = True,
        router_init_bias: float = -3.0,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.active_layers = (
            list(range(num_layers)) if active_layers is None else list(active_layers)
        )

        kv_dim = num_kv_heads * head_dim
        self.tau_phys = nn.Parameter(torch.randn(1, 1, d_enc) * 0.02)

        self.to_k = nn.ModuleDict({str(l): nn.Linear(d_enc, kv_dim, bias=False) for l in self.active_layers})
        self.to_v = nn.ModuleDict({str(l): nn.Linear(d_enc, kv_dim, bias=False) for l in self.active_layers})
        self.k_ln = nn.ModuleDict({str(l): nn.LayerNorm(head_dim) for l in self.active_layers})
        self.alpha_k = nn.ParameterDict({
            str(l): nn.Parameter(torch.full((1, num_kv_heads, 1, head_dim), 2.5))
            for l in self.active_layers
        })
        self.eta = nn.ParameterDict({
            str(l): nn.Parameter(torch.tensor(-2.0)) for l in self.active_layers
        })

        if use_router:
            self.routers = nn.ModuleDict({str(l): nn.Linear(hidden_size, 1) for l in self.active_layers})
            for layer_router in self.routers.values():
                nn.init.zeros_(layer_router.weight)
                nn.init.constant_(layer_router.bias, router_init_bias)
        else:
            self.routers = None

    def project_kv(self, slots: torch.Tensor, dtype: torch.dtype) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
        z = slots + self.tau_phys
        bsz, n_slots, _ = z.shape
        out: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for l in self.active_layers:
            key = str(l)
            k = self.to_k[key](z).view(bsz, n_slots, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = self.to_v[key](z).view(bsz, n_slots, self.num_kv_heads, self.head_dim).transpose(1, 2)
            k = (self.alpha_k[key] * self.k_ln[key](k)).to(dtype)
            v = (torch.sigmoid(self.eta[key]) * v).to(dtype)
            out[l] = (k, v)
        return out

    def router_map(self) -> Optional[Dict[int, nn.Module]]:
        if self.routers is None:
            return None
        return {l: self.routers[str(l)] for l in self.active_layers}


def forward_with_cmp(
    model: nn.Module,
    input_ids: torch.Tensor,
    inv_freq: torch.Tensor,
    kv_phys: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
    routers: Optional[Dict[int, nn.Module]] = None,
    return_layer_gates: bool = False,
):
    """Frozen Qwen2/Llama forward pass with pre-RoPE physics queries and LRP-KV.

    Uninjected layers (l not in kv_phys) run native causal SDPA untouched.
    """
    bsz, seq_len = input_ids.shape
    cfg = model.config
    hq = cfg.num_attention_heads
    hkv = getattr(cfg, "num_key_value_heads", hq)
    head_dim = cfg.hidden_size // hq
    n_rep = hq // hkv
    scale = 1.0 / math.sqrt(head_dim)

    h = model.model.embed_tokens(input_ids)
    pos = torch.arange(seq_len, device=input_ids.device)
    causal_mask = torch.triu(
        torch.full((seq_len, seq_len), float("-inf"), device=input_ids.device), diagonal=1
    ).view(1, 1, seq_len, seq_len)

    rho_sum = None
    routed_count = 0
    layer_gates = {} if return_layer_gates else None

    for l, layer in enumerate(model.model.layers):
        residual = h
        x = layer.input_layernorm(h)

        q_raw = layer.self_attn.q_proj(x).view(bsz, seq_len, hq, head_dim).transpose(1, 2)
        k_txt = layer.self_attn.k_proj(x).view(bsz, seq_len, hkv, head_dim).transpose(1, 2)
        v_txt = layer.self_attn.v_proj(x).view(bsz, seq_len, hkv, head_dim).transpose(1, 2)

        q_rot = apply_rope(q_raw, pos, inv_freq)
        k_rot = apply_rope(k_txt, pos, inv_freq)
        k_rep = k_rot.repeat_interleave(n_rep, dim=1)
        v_rep = v_txt.repeat_interleave(n_rep, dim=1)

        if kv_phys is not None and l in kv_phys:
            kp, vp = kv_phys[l]
            kp_rep = kp.repeat_interleave(n_rep, dim=1)
            vp_rep = vp.repeat_interleave(n_rep, dim=1)

            # Pre-RoPE query against unrotated physical keys (Section 6.5)
            logits_phys = torch.matmul(q_raw.float(), kp_rep.float().transpose(-1, -2)) * scale
            if routers is not None and l in routers:
                gate_logit = routers[l](x.float())
                logits_phys = logits_phys + F.logsigmoid(gate_logit).unsqueeze(1)
                rho = torch.sigmoid(gate_logit).squeeze(-1)
                rho_sum = rho if rho_sum is None else rho_sum + rho
                routed_count += 1
                if return_layer_gates:
                    layer_gates[l] = rho.detach()

            logits_txt = torch.matmul(q_rot.float(), k_rep.float().transpose(-1, -2)) * scale + causal_mask
            weights = F.softmax(torch.cat([logits_phys, logits_txt], dim=-1), dim=-1).to(h.dtype)
            values = torch.cat([vp_rep.to(h.dtype), v_rep], dim=-2)
            attn_out = torch.matmul(weights, values)
        else:
            attn_out = F.scaled_dot_product_attention(q_rot, k_rep, v_rep, is_causal=(seq_len > 1))

        h = residual + layer.self_attn.o_proj(
            attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, cfg.hidden_size)
        )
        h = h + layer.mlp(layer.post_attention_layernorm(h))

    logits = model.lm_head(model.model.norm(h))
    mean_rho = (rho_sum / routed_count) if routed_count > 0 else None
    return logits, mean_rho, layer_gates


def cmp_training_loss(
    phys_logits: torch.Tensor,
    phys_targets: torch.Tensor,
    text_logits: torch.Tensor,
    frozen_text_probs: torch.Tensor,
    text_mean_rho: torch.Tensor,
    lambda_kl: float = 0.5,
    lambda_rho: float = 4.0,
) -> torch.Tensor:
    """Three-term CMP objective (Eq. 10) with one-sided router sparsity."""
    loss_task = F.cross_entropy(phys_logits.float(), phys_targets)
    vocab = text_logits.size(-1)
    log_p = F.log_softmax(text_logits[:, :-1, :].float(), dim=-1).reshape(-1, vocab)
    loss_kl = F.kl_div(log_p, frozen_text_probs.reshape(-1, vocab), reduction="batchmean")
    loss_route = text_mean_rho.mean()
    return loss_task + lambda_kl * loss_kl + lambda_rho * loss_route
  
