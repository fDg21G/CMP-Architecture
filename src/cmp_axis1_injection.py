# cmp_axis1_injection.py
# AXIS 1: Layer-wise Physics KV-Prefix Injection for LLaMA / Mistral

import torch
import torch.nn as nn
import math
import types
from typing import Optional, Tuple, List
from transformers.models.llama.modeling_llama import LlamaAttention, apply_rotary_pos_emb, repeat_kv

class PhysicsKVProjector(nn.Module):
    def __init__(self, phys_dim: int, head_dim: int, n_kv_heads: int):
        super().__init__()
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        kv_dim = n_kv_heads * head_dim

        self.to_k = nn.Linear(phys_dim, kv_dim, bias=False)
        self.to_v = nn.Linear(phys_dim, kv_dim, bias=False)
        nn.init.normal_(self.to_k.weight, std=0.02)
        nn.init.normal_(self.to_v.weight, std=0.02)

        # FIX: Zero-Initialized Gating. Start at -5.0 (sigmoid = ~0.007)
        self.gate = nn.Parameter(torch.full((1,), -5.0))

    def forward(self, physics_slots: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, K, _ = physics_slots.shape
        H, Hd = self.n_kv_heads, self.head_dim
        k_phys = self.to_k(physics_slots).view(B, K, H, Hd).transpose(1, 2)
        v_phys = self.to_v(physics_slots).view(B, K, H, Hd).transpose(1, 2)
        gate_val = torch.sigmoid(self.gate)
        return gate_val * k_phys, gate_val * v_phys

def make_physics_aware_forward(original_attention: LlamaAttention, kv_projector: PhysicsKVProjector, n_heads: int, n_kv_heads: int):
    def physics_aware_forward(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, position_ids: Optional[torch.LongTensor] = None, past_key_value=None, output_attentions: bool = False, use_cache: bool = False, cache_position: Optional[torch.LongTensor] = None, physics_slots: Optional[torch.Tensor] = None, **kwargs):
        B, L, _ = hidden_states.shape
        head_dim = self.head_dim

        query_states = self.q_proj(hidden_states).view(B, L, n_heads, head_dim).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(B, L, n_kv_heads, head_dim).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(B, L, n_kv_heads, head_dim).transpose(1, 2)

        # RoPE is only applied to text keys, not physics keys
        cos, sin = self.rotary_emb(value_states, position_ids)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_value is not None:
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_position)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        # Retrieve physics_slots from pre-hook cache
        if hasattr(self, '_physics_slots_cache') and self._physics_slots_cache is not None:
            physics_slots = self._physics_slots_cache
        
        # Physics KV Injection
        if physics_slots is not None:
            k_phys, v_phys = kv_projector(physics_slots)
            k_phys = repeat_kv(k_phys, self.num_key_value_groups)
            v_phys = repeat_kv(v_phys, self.num_key_value_groups)

            key_states = torch.cat([k_phys, key_states], dim=2)
            value_states = torch.cat([v_phys, value_states], dim=2)

            if attention_mask is not None:
                K_slots = k_phys.shape[2]
                phys_mask = torch.zeros(B, 1, L, K_slots, dtype=attention_mask.dtype, device=attention_mask.device)
                attention_mask = torch.cat([phys_mask, attention_mask], dim=-1)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(head_dim)
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_output = torch.matmul(attn_weights, value_states).transpose(1, 2).reshape(B, L, -1)
        return self.o_proj(attn_output), None, past_key_value

    return physics_aware_forward

class CMPWrappedModel(nn.Module):
    def __init__(self, llm: nn.Module, phys_dim: int = 256, freeze_llm: bool = True):
        super().__init__()
        self.llm = llm
        cfg = llm.config
        self.n_layers = cfg.num_hidden_layers
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
        self.head_dim = cfg.hidden_size // cfg.num_attention_heads
        self.hidden_size = cfg.hidden_size

        if freeze_llm:
            for param in self.llm.parameters():
                param.requires_grad_(False)

        self.kv_projectors = nn.ModuleList([PhysicsKVProjector(phys_dim, self.head_dim, self.n_kv_heads) for _ in range(self.n_layers)])

        for attn_module, projector in zip(self._get_attention_layers(), self.kv_projectors):
            new_forward = make_physics_aware_forward(attn_module, projector, self.n_heads, self.n_kv_heads)
            attn_module.forward = types.MethodType(new_forward, attn_module)

        self.phys_input_norm = nn.LayerNorm(phys_dim) if phys_dim != self.hidden_size else nn.Identity()

    def _get_attention_layers(self) -> List[nn.Module]:
        return [layer.self_attn for layer in self.llm.model.layers]

    def forward(self, input_ids: torch.LongTensor, attention_mask: Optional[torch.Tensor] = None, physics_slots: Optional[torch.Tensor] = None, labels: Optional[torch.LongTensor] = None, **kwargs):
        if physics_slots is not None:
            physics_slots = self.phys_input_norm(physics_slots)

        self._current_physics_slots = physics_slots
        hooks = []
        for attn_layer in self._get_attention_layers():
            hook = attn_layer.register_forward_pre_hook(self._physics_injection_pre_hook)
            hooks.append(hook)

        try:
            outputs = self.llm(input_ids=input_ids, attention_mask=attention_mask, labels=labels, **kwargs)
        finally:
            for hook in hooks:
                hook.remove()
            self._current_physics_slots = None
            
        return outputs

    def _physics_injection_pre_hook(self, module, args):
        if self._current_physics_slots is not None:
            module._physics_slots_cache = self._current_physics_slots
        return args