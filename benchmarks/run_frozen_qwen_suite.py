#!/usr/bin/env python3
# =============================================================================
# benchmarks/run_frozen_qwen_suite.py
# Reproduces Tables 5, 9, 10 & Dual-Rate Decode Latency on Frozen Qwen2.5-0.5B:
#   - Table 5: Leakage-free future N-body (shared EGNN) & Real MuJoCo v5
#              (Hopper-v5, Walker2d-v5), parameter-matched (425K vs. 426K)
#   - Table 9: Mid-generation KV-cache staleness audit (L=46, B=64, K=8)
#   - Table 10: General English perplexity (Base vs. Active vs. V=0 vs. Masked)
#   - Section 9.4: Single-token autoregressive decode latency on Tesla T4
# =============================================================================
import math
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.cmp_architecture import (
    ArticulatedCayleyEncoder,
    EGNNPhysicsEncoder,
    LayerWiseGQAKVInjector,
    Yoshida4Integrator,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_CUDA = device.type == "cuda"
MODEL_DTYPE = torch.float16 if USE_CUDA else torch.float32
MODEL_ID = "Qwen/Qwen2.5-0.5B"


def build_cache(kv_list):
    cache = DynamicCache()
    for l, (k, v) in enumerate(kv_list):
        cache.update(k, v, l)
    return cache


def extract_kv(cache, n_layers):
    if hasattr(cache, "key_cache"):
        return [(cache.key_cache[l], cache.value_cache[l]) for l in range(n_layers)]
    if hasattr(cache, "layers"):
        return [(cache.layers[l].keys, cache.layers[l].values) for l in range(n_layers)]
    return [(cache[l][0], cache[l][1]) for l in range(n_layers)]


class FrozenQwenGrounded(nn.Module):
    def __init__(self, llm, encoder, mode: str = "cmp_kv", d_enc: int = 64, n_slots: int = 8):
        super().__init__()
        self.llm = llm
        self.encoder = encoder
        self.mode = mode
        self.n_slots = n_slots
        cfg = llm.config
        if mode == "cmp_kv":
            self.injector = LayerWiseGQAKVInjector(
                n_layers=cfg.num_hidden_layers,
                d_in=d_enc,
                h_q=cfg.num_attention_heads,
                h_kv=cfg.num_key_value_heads,
                d_h=cfg.hidden_size // cfg.num_attention_heads,
            )
        else:
            # Parameter-matched Layer-0 prefix projector (~426K total with encoder)
            self.prefix_mlp = nn.Sequential(
                nn.LayerNorm(d_enc),
                nn.Linear(d_enc, 416),
                nn.GELU(),
                nn.Linear(416, cfg.hidden_size),
            )

    def forward(self, x_in, f_in, prompt_ids):
        Z = self.encoder(x_in, f_in)
        B, L = prompt_ids.shape
        attn_mask = LayerWiseGQAKVInjector.build_attention_mask(
            B, self.n_slots, L, x_in.device, physics_active=True
        )
        if self.mode == "cmp_kv":
            cache = build_cache(self.injector.project_all_layers(Z, dtype=MODEL_DTYPE))
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=USE_CUDA):
                out = self.llm(
                    input_ids=prompt_ids,
                    past_key_values=cache,
                    attention_mask=attn_mask,
                    use_cache=True,
                )
            return out.logits[:, -1, :].float()

        txt_emb = self.llm.get_input_embeddings()(prompt_ids)
        full_emb = torch.cat([self.prefix_mlp(Z).to(txt_emb.dtype), txt_emb], dim=1)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=USE_CUDA):
            out = self.llm(inputs_embeds=full_emb, attention_mask=attn_mask, use_cache=False)
        return out.logits[:, -1, :].float()


def train_eval(
    llm,
    tokenizer,
    digit_ids,
    enc_fn,
    mode,
    prompt,
    tr_x,
    tr_f,
    tr_yb,
    id_x,
    id_f,
    id_yb,
    id_yc,
    od_x,
    od_f,
    od_yb,
    od_yc,
    bin_centers,
    seed=0,
    epochs=24,
    bs=32,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = FrozenQwenGrounded(llm, enc_fn(), mode=mode, d_enc=64, n_slots=8).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    p_toks = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_CUDA)

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(tr_x.shape[0], device=device)
        for i in range(0, tr_x.shape[0], bs):
            idx = perm[i : i + bs]
            xb, yb = tr_x[idx], tr_yb[idx]
            fb = tr_f[idx] if tr_f is not None else None
            opt.zero_grad()
            logits = model(xb, fb, p_toks.expand(xb.shape[0], -1))
            loss = F.cross_entropy(logits, digit_ids[yb])
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(opt)
            scaler.update()
        sched.step()

    @torch.no_grad()
    def evaluate(ex, ef, eyb, eyc):
        model.eval()
        outs = []
        for i in range(0, ex.shape[0], bs):
            xb = ex[i : i + bs]
            fb = ef[i : i + bs] if ef is not None else None
            outs.append(model(xb, fb, p_toks.expand(xb.shape[0], -1)))
        logits = torch.cat(outs, 0)
        d_logits = logits[:, digit_ids]
        preds = d_logits.argmax(dim=-1)
        strict = (preds == eyb).float().mean().item() * 100.0
        tol1 = ((preds - eyb).abs() <= 1).float().mean().item() * 100.0
        y_hat = (F.softmax(d_logits, dim=-1) * bin_centers.unsqueeze(0)).sum(dim=-1)
        mse = F.mse_loss(y_hat, eyc).item()
        return strict, tol1, mse

    return model, n_params, evaluate(id_x, id_f, id_yb, id_yc), evaluate(od_x, od_f, od_yb, od_yc)


def collect_mujoco(base_name, n_eps=30, steps=45, horizon=10, g_scale=1.0, seed=0):
    env = gym.make(f"{base_name}-v5")
    env.unwrapped.model.opt.gravity[2] *= g_scale
    Xs, Ys = [], []
    for ep in range(n_eps):
        env.reset(seed=seed * 500 + ep)
        qs, vs, cs = [], [], []
        for _ in range(steps + horizon):
            _, _, term, trunc, _ = env.step(env.action_space.sample())
            qs.append(env.unwrapped.data.qpos.copy())
            vs.append(env.unwrapped.data.qvel.copy())
            cs.append(np.linalg.norm(env.unwrapped.data.cfrc_ext, axis=-1))
            if term or trunc:
                break
        if len(qs) > horizon + 2:
            for t in range(0, len(qs) - horizon, 2):
                Xs.append(np.concatenate([qs[t], vs[t], np.log1p(cs[t])]).astype(np.float32))
                Ys.append(float(qs[t + horizon][0] + 0.15 * vs[t + horizon][0]))
    env.close()
    return (
        torch.tensor(np.array(Xs), device=device),
        torch.tensor(np.array(Ys), dtype=torch.float32, device=device),
    )


def main():
    print(f"[*] Loading frozen {MODEL_ID} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    try:
        llm = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=MODEL_DTYPE).to(device)
    except TypeError:
        llm = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=MODEL_DTYPE).to(device)
    llm.eval()
    for p in llm.parameters():
        p.requires_grad = False

    digit_ids = torch.tensor(
        [tokenizer.encode(str(d), add_special_tokens=False)[-1] for d in range(10)],
        device=device,
    )
    n_layers = llm.config.num_hidden_layers

    # --- Table 5 (Part A): Future N-Body (Shared EGNN, Trajectory-Disjoint) ---
    print("\n=== Table 5 (A): Leakage-Free Future N-Body on Frozen Qwen2.5-0.5B (3 Seeds) ===")
    torch.manual_seed(42)
    integ = Yoshida4Integrator(G=1.0, softening=0.15)
    m_b = torch.ones((120, 32, 1), device=device)
    q_b = torch.randn(120, 32, 3, device=device) * 1.2
    p_b = torch.randn(120, 32, 3, device=device) * 0.8
    qs_h, ps_h, fs_h = [], [], []
    for st in range(95):
        q_b, p_b, pf = integ.step(q_b, p_b, m_b, dt=0.02)
        if st >= 10:
            qs_h.append(q_b.clone())
            ps_h.append(p_b.clone())
            fs_h.append(pf.clone())

    def pack_nb(slc, t_list):
        Ss, Fs, Ys = [], [], []
        for ti in t_list:
            Ss.append(torch.cat([qs_h[ti][slc], ps_h[ti][slc]], dim=-1))
            Fs.append(fs_h[ti][slc])
            qf = qs_h[ti + 20][slc]
            Ys.append(torch.log(torch.std(qf - qf.mean(1, keepdim=True), dim=(1, 2)) + 1e-5))
        return torch.cat(Ss, 0), torch.cat(Fs, 0), torch.cat(Ys, 0)

    tr_S, tr_F, tr_yc = pack_nb(slice(0, 80), [0, 5, 10, 15])
    id_S, id_F, id_yc = pack_nb(slice(80, 120), [0, 5, 10, 15])
    od_S, od_F, od_yc = pack_nb(slice(80, 120), [45, 50, 55, 60])
    edges_nb = torch.quantile(tr_yc, torch.linspace(0, 1, 11, device=device))
    bc_nb = 0.5 * (edges_nb[:-1] + edges_nb[1:])
    tr_yb_nb = torch.bucketize(tr_yc, edges_nb[1:-1]).clamp(0, 9)
    id_yb_nb = torch.bucketize(id_yc, edges_nb[1:-1]).clamp(0, 9)
    od_yb_nb = torch.bucketize(od_yc, edges_nb[1:-1]).clamp(0, 9)

    prompt_nb = "Predict the future chaotic spatial-spread decile bin (0-9): "
    saved_cmp = None
    for mode in ["cmp_kv", "prefix"]:
        id_s, od_s, od_m = [], [], []
        np_cnt = 0
        for seed in range(3):
            mod, np_cnt, im, om = train_eval(
                llm,
                tokenizer,
                digit_ids,
                lambda: EGNNPhysicsEncoder(d=64, n_slots=8),
                mode,
                prompt_nb,
                tr_S,
                tr_F,
                tr_yb_nb,
                id_S,
                id_F,
                id_yb_nb,
                id_yc,
                od_S,
                od_F,
                od_yb_nb,
                od_yc,
                bc_nb,
                seed=seed,
            )
            if mode == "cmp_kv" and seed == 0:
                saved_cmp = mod
            id_s.append(im[0])
            od_s.append(om[0])
            od_m.append(om[2])
        print(
            f"  [N-Body | {mode:6s} | Params={np_cnt}] "
            f"ID Strict: {np.mean(id_s):.2f}±{np.std(id_s):.2f}% | "
            f"OOD Strict: {np.mean(od_s):.2f}±{np.std(od_s):.2f}% | "
            f"OOD MSE: {np.mean(od_m):.4f}"
        )

    # --- Table 5 (Part B): Real MuJoCo v5 ---
    print("\n=== Table 5 (B): Real MuJoCo Hopper-v5 & Walker2d-v5 on Frozen Qwen2.5-0.5B (3 Seeds) ===")
    for env_base in ["Hopper", "Walker2d"]:
        trx, tryc = collect_mujoco(env_base, n_eps=45, g_scale=1.0, seed=1)
        idx, idyc = collect_mujoco(env_base, n_eps=18, g_scale=1.0, seed=2)
        odx, odyc = collect_mujoco(env_base, n_eps=22, g_scale=1.5, seed=3)
        mu, sd = trx.mean(0, keepdim=True), trx.std(0, keepdim=True) + 1e-5
        trx, idx, odx = (trx - mu) / sd, (idx - mu) / sd, (odx - mu) / sd
        em = torch.quantile(tryc, torch.linspace(0, 1, 11, device=device))
        bcm = 0.5 * (em[:-1] + em[1:])
        tryb = torch.bucketize(tryc, em[1:-1]).clamp(0, 9)
        idyb = torch.bucketize(idyc, em[1:-1]).clamp(0, 9)
        odyb = torch.bucketize(odyc, em[1:-1]).clamp(0, 9)
        pmj = f"Robot {env_base} telemetry -> future stability bin (0-9): "

        for mode in ["cmp_kv", "prefix"]:
            id_s, od_s, od_t1, od_m = [], [], [], []
            for seed in range(3):
                _, _, im, om = train_eval(
                    llm,
                    tokenizer,
                    digit_ids,
                    lambda din=trx.shape[1]: ArticulatedCayleyEncoder(din, d=64, n_slots=8),
                    mode,
                    pmj,
                    trx,
                    None,
                    tryb,
                    idx,
                    None,
                    idyb,
                    idyc,
                    odx,
                    None,
                    odyb,
                    odyc,
                    bcm,
                    seed=seed,
                )
                id_s.append(im[0])
                od_s.append(om[0])
                od_t1.append(om[1])
                od_m.append(om[2])
            print(
                f"  [{env_base}-v5 | {mode:6s}] "
                f"ID Strict: {np.mean(id_s):.2f}% | OOD Strict: {np.mean(od_s):.2f}% | "
                f"OOD Tol-1: {np.mean(od_t1):.2f}% | OOD MSE: {np.mean(od_m):.4f}"
            )

    # --- Table 9: KV-Cache Staleness Audit (L=46, B=64, K=8) ---
    print("\n=== Table 9: KV-Cache Staleness Audit (L=46, B=64, K=8) ===")
    ctx_str = "Telemetry log: initial trajectory stabilized, tracking cluster evolution over multiple steps. " * 3
    ctx_ids = tokenizer(ctx_str, return_tensors="pt").input_ids.to(device)
    qry_ids = tokenizer(prompt_nb, return_tensors="pt").input_ids.to(device)
    full_ids = torch.cat([ctx_ids, qry_ids], dim=1)
    B_st = 64
    S_old, F_old = id_S[:B_st], id_F[:B_st]
    S_new, F_new, y_new = id_S[B_st : 2 * B_st], id_F[B_st : 2 * B_st], id_yb_nb[B_st : 2 * B_st]

    saved_cmp.eval()
    with torch.no_grad():
        kv_old = saved_cmp.injector.project_all_layers(
            saved_cmp.encoder(S_old, F_old), dtype=MODEL_DTYPE
        )
        kv_new = saved_cmp.injector.project_all_layers(
            saved_cmp.encoder(S_new, F_new), dtype=MODEL_DTYPE
        )
        am_full = LayerWiseGQAKVInjector.build_attention_mask(
            B_st, 8, full_ids.shape[1], device, physics_active=True
        )

        if USE_CUDA:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_ex = llm(
            input_ids=full_ids.expand(B_st, -1),
            past_key_values=build_cache(kv_new),
            attention_mask=am_full,
        )
        if USE_CUDA:
            torch.cuda.synchronize()
        t_ex = (time.perf_counter() - t0) * 1000.0
        l_ex = out_ex.logits[:, -1, digit_ids].float()
        acc_ex = (l_ex.argmax(-1) == y_new).float().mean().item() * 100.0

        am_ctx = LayerWiseGQAKVInjector.build_attention_mask(
            B_st, 8, ctx_ids.shape[1], device, physics_active=True
        )
        old_tup = extract_kv(
            llm(
                input_ids=ctx_ids.expand(B_st, -1),
                past_key_values=build_cache(kv_old),
                attention_mask=am_ctx,
                use_cache=True,
            ).past_key_values,
            n_layers,
        )

        if USE_CUDA:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        merged = [
            (
                torch.cat([kv_new[l][0], old_tup[l][0][:, :, 8:, :]], dim=2),
                torch.cat([kv_new[l][1], old_tup[l][1][:, :, 8:, :]], dim=2),
            )
            for l in range(n_layers)
        ]
        out_st = llm(
            input_ids=qry_ids.expand(B_st, -1),
            past_key_values=build_cache(merged),
            attention_mask=am_full,
        )
        if USE_CUDA:
            torch.cuda.synchronize()
        t_st = (time.perf_counter() - t0) * 1000.0
        l_st = out_st.logits[:, -1, digit_ids].float()
        acc_st = (l_st.argmax(-1) == y_new).float().mean().item() * 100.0
        kl = F.kl_div(
            F.log_softmax(l_st, dim=-1), F.softmax(l_ex, dim=-1), reduction="batchmean"
        ).item()

        out_nr = llm(
            input_ids=qry_ids.expand(B_st, -1),
            past_key_values=build_cache(old_tup),
            attention_mask=am_full,
        )
        acc_nr = (out_nr.logits[:, -1, digit_ids].float().argmax(-1) == y_new).float().mean().item() * 100.0

    print(f"  Exact Re-Prefill    -> Acc: {acc_ex:5.2f}% | Time: {t_ex:6.2f} ms")
    print(f"  Amortized O(K)      -> Acc: {acc_st:5.2f}% | Time: {t_st:6.2f} ms ({t_ex / t_st:.2f}x) | KL: {kl:.4f}")
    print(f"  Stale (No Refresh)  -> Acc: {acc_nr:5.2f}%")

    # --- Table 10: Language Preservation & Dual-Rate Decode Latency ---
    print("\n=== Table 10: General English Perplexity Preservation & Single-Token Decode Rate ===")
    texts = [
        "In Hamiltonian mechanics, a symplectic integrator preserves the canonical two-form along discrete trajectories.",
        "Modern robotics requires low-latency perception pipelines capable of synchronizing sensor streams with control loops.",
        "The quick brown fox jumps over the lazy dog while scientists analyze orbital dynamics around a binary star.",
    ]
    with torch.no_grad():
        kv1 = saved_cmp.injector.project_all_layers(
            saved_cmp.encoder(id_S[:1], id_F[:1]), dtype=MODEL_DTYPE
        )
        kv0 = [(k, torch.zeros_like(v)) for k, v in kv1]
        p_base, p_act, p_v0, p_msk = [], [], [], []
        for txt in texts:
            ids = tokenizer(txt, return_tensors="pt").input_ids.to(device)
            p_base.append(math.exp(llm(input_ids=ids, labels=ids).loss.item()))
            for kv_use, active_mask, bucket in [(kv1, True, p_act), (kv0, True, p_v0), (kv1, False, p_msk)]:
                am = LayerWiseGQAKVInjector.build_attention_mask(
                    1, 8, ids.shape[1], device, physics_active=active_mask
                )
                o = llm(input_ids=ids, past_key_values=build_cache(kv_use), attention_mask=am)
                loss_t = F.cross_entropy(
                    o.logits[:, :-1, :].float().reshape(-1, o.logits.size(-1)),
                    ids[:, 1:].reshape(-1),
                )
                bucket.append(math.exp(loss_t.item()))
        print(
            f"  Base Frozen Model: {np.mean(p_base):.2f} | Active Slots: {np.mean(p_act):.2f} | "
            f"V=0: {np.mean(p_v0):.2f} | Masked (mask[:,:K]=0): {np.mean(p_msk):.2f}"
        )

        # Single-token autoregressive decode latency (B=1)
        am1 = LayerWiseGQAKVInjector.build_attention_mask(
            1, 8, qry_ids.shape[1], device, physics_active=True
        )
        o1 = llm(
            input_ids=qry_ids,
            past_key_values=build_cache(kv1),
            attention_mask=am1,
            use_cache=True,
        )
        nt, past = o1.logits[:, -1:, :].argmax(-1), o1.past_key_values
        if USE_CUDA:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for step in range(20):
            ams = torch.ones((1, 8 + qry_ids.shape[1] + step + 1), dtype=torch.long, device=device)
            os_ = llm(input_ids=nt, past_key_values=past, attention_mask=ams, use_cache=True)
            nt, past = os_.logits[:, -1:, :].argmax(-1), os_.past_key_values
        if USE_CUDA:
            torch.cuda.synchronize()
        ms_tok = ((time.perf_counter() - t0) / 20) * 1000.0
        print(f"  Real Qwen2.5-0.5B Decode Latency (B=1, T4): {ms_tok:.2f} ms/token ({1000.0 / ms_tok:.1f} tok/s)")


if __name__ == "__main__":
    main()
  
