"""Minimal pure-torch Llama-family decoder (SmolLM / Llama-2/3 tensor naming), no transformers.

Why our own forward: (1) the sandbox runs `python -I` with no repo on sys.path and we do not
want weight programs to depend on transformers; this file is copied into the sandbox as a
read-only helper (`from wsp_student import Student`) so programs can run forward probes;
(2) the evaluator runs base and edited students through the *same* code path, deterministically.

Supported: HF `LlamaForCausalLM` (SmolLM, Llama), `Qwen2ForCausalLM` (q/k/v biases) and
`Qwen3ForCausalLM` (per-head q_norm/k_norm) checkpoints; rope scaling of type `llama3` only (Llama-3.1/3.2). Tied or untied
embeddings. Batches may be left-padded: pass `mask` ([B, T] bool, True = real token).

Self-contained on purpose: only `torch`, `json`, `math` imports.
"""
from __future__ import annotations

import json
import math

import torch
import torch.nn.functional as F

REQUIRED_CFG = ("vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
                "num_attention_heads", "num_key_value_heads")


def norm_cfg(cfg: dict) -> dict:
    c = {k: cfg[k] for k in REQUIRED_CFG}
    c["rms_norm_eps"] = float(cfg.get("rms_norm_eps", 1e-5))
    rp = cfg.get("rope_parameters") or {}  # transformers>=5 moves rope_theta here
    theta = cfg.get("rope_theta") or rp.get("rope_theta") or 10000.0
    c["rope_theta"] = float(theta)
    c["tie_word_embeddings"] = bool(cfg.get("tie_word_embeddings", True))
    c["head_dim"] = int(cfg.get("head_dim") or c["hidden_size"] // c["num_attention_heads"])
    rs = cfg.get("rope_scaling") or (rp if rp.get("rope_type", "default") != "default" else None) or cfg.get("rope_llama3")
    if rs:
        if rs.get("rope_type", "llama3") != "llama3":
            raise NotImplementedError(f"rope scaling {rs.get('rope_type')!r} not supported by wsp_student")
        # Llama-3.1/3.2: low rotary frequencies are slowed by `factor`, with a smooth band in between
        c["rope_llama3"] = {k: float(rs[k]) for k in ("factor", "low_freq_factor", "high_freq_factor", "original_max_position_embeddings")}
    return c


def tiny_config(**over) -> dict:
    """Tiny config for CPU unit tests (random init)."""
    c = dict(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
             num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-5, rope_theta=10000.0,
             tie_word_embeddings=True)
    c.update(over)
    return c


def random_weights(cfg: dict, seed: int, dtype=torch.float32) -> dict[str, torch.Tensor]:
    """Randomly initialised student with HF Llama tensor names (stand-in for a checkpoint)."""
    c = norm_cfg(cfg)
    g = torch.Generator().manual_seed(seed)
    d, f, hd = c["hidden_size"], c["intermediate_size"], c["head_dim"]
    nh, nkv, V = c["num_attention_heads"], c["num_key_value_heads"], c["vocab_size"]

    def w(o, i, std=None):
        return (torch.randn(o, i, generator=g) * (std or 1.0 / math.sqrt(i))).to(dtype)

    sd = {"model.embed_tokens.weight": (torch.randn(V, d, generator=g)).to(dtype),
          "model.norm.weight": torch.ones(d, dtype=dtype)}
    if not c["tie_word_embeddings"]:
        sd["lm_head.weight"] = w(V, d)
    for i in range(c["num_hidden_layers"]):
        p = f"model.layers.{i}."
        sd[p + "input_layernorm.weight"] = torch.ones(d, dtype=dtype)
        sd[p + "post_attention_layernorm.weight"] = torch.ones(d, dtype=dtype)
        sd[p + "self_attn.q_proj.weight"] = w(nh * hd, d)
        sd[p + "self_attn.k_proj.weight"] = w(nkv * hd, d)
        sd[p + "self_attn.v_proj.weight"] = w(nkv * hd, d)
        sd[p + "self_attn.o_proj.weight"] = w(d, nh * hd)
        sd[p + "mlp.gate_proj.weight"] = w(f, d)
        sd[p + "mlp.up_proj.weight"] = w(f, d)
        sd[p + "mlp.down_proj.weight"] = w(d, f)
    return sd


def load_hf_config(model_dir) -> dict:
    with open(f"{model_dir}/config.json") as fh:
        return norm_cfg(json.load(fh))


def _rms(x, w, eps):
    x32 = x.float()
    return x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps) * w.float()


def _rot_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


class Student:
    """Inference-only forward. `weights` may be any dtype; compute is float32 on CPU by default."""

    def __init__(self, cfg: dict, weights: dict[str, torch.Tensor], device: str = "cpu", dtype=torch.float32):
        """dtype=torch.bfloat16 halves memory on GPU (norms/softmax still computed in float32)."""
        self.c = norm_cfg(cfg)
        self.dt = dtype
        self.w = {k: v.to(device=device, dtype=dtype) for k, v in weights.items()}
        self.device = device

    def unembed(self) -> torch.Tensor:
        return self.w["model.embed_tokens.weight"] if self.c["tie_word_embeddings"] else self.w["lm_head.weight"]

    def _lin(self, x, name):
        y = x.to(self.dt) @ self.w[name + ".weight"].T
        b = self.w.get(name + ".bias")
        return y + b if b is not None else y

    @torch.no_grad()
    def forward(self, ids, capture: bool = False, mask=None, last_only: bool = False):
        """ids: LongTensor [B, T]; optional left-padding `mask` [B, T] (True = real token).
        last_only=True returns logits for the final position only ([B, 1, V]).
        Returns logits [B, T, V] and, if capture, per-layer activations: resid_in[i], attn_in[i]
        (input to q/k/v), o_in[i] (input to o_proj), attn_out[i], mlp_norm_in[i] (input to gate/up),
        mlp_in[i] (input to down_proj, i.e. act(gate)*up), resid_out[i], final_hidden (post final norm)."""
        c, w = self.c, self.w
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        B, T = ids.shape
        nh, nkv, hd, eps = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"], c["rms_norm_eps"]
        if mask is None:
            pos = torch.arange(T, device=self.device).expand(B, T)
            attn_mask = None
        else:
            mask = torch.as_tensor(mask, dtype=torch.bool, device=self.device)
            pos = (mask.long().cumsum(-1) - 1).clamp(min=0)
            causal = torch.ones(T, T, dtype=torch.bool, device=self.device).tril()
            attn_mask = causal[None, None] & mask[:, None, None, :]
            attn_mask = attn_mask | torch.eye(T, dtype=torch.bool, device=self.device)[None, None]  # pad rows attend self
        inv = 1.0 / (c["rope_theta"] ** (torch.arange(0, hd, 2, dtype=torch.float32, device=self.device) / hd))
        if c.get("rope_llama3"):   # same arithmetic as transformers' _compute_llama3_parameters
            r3 = c["rope_llama3"]
            old = r3["original_max_position_embeddings"]
            wavelen = 2 * math.pi / inv
            scaled = torch.where(wavelen > old / r3["low_freq_factor"], inv / r3["factor"], inv)
            smooth = (old / wavelen - r3["low_freq_factor"]) / (r3["high_freq_factor"] - r3["low_freq_factor"])
            mid = ~(wavelen < old / r3["high_freq_factor"]) & ~(wavelen > old / r3["low_freq_factor"])
            inv = torch.where(mid, (1 - smooth) * scaled / r3["factor"] + smooth * scaled, scaled)
        fr = pos.float()[..., None] * inv  # [B, T, hd/2]
        emb = torch.cat((fr, fr), dim=-1)
        cos, sin = emb.cos()[:, None], emb.sin()[:, None]
        h = w["model.embed_tokens.weight"][ids]
        cap = {"resid_in": [], "attn_in": [], "o_in": [], "attn_out": [], "mlp_norm_in": [], "mlp_in": [], "resid_out": []} if capture else None
        for i in range(c["num_hidden_layers"]):
            p = f"model.layers.{i}."
            if capture:
                cap["resid_in"].append(h)
            x = _rms(h, w[p + "input_layernorm.weight"], eps)
            if capture:
                cap["attn_in"].append(x)  # input to q/k/v
            q = self._lin(x, p + "self_attn.q_proj").view(B, T, nh, hd)
            k = self._lin(x, p + "self_attn.k_proj").view(B, T, nkv, hd)
            v = self._lin(x, p + "self_attn.v_proj").view(B, T, nkv, hd)
            if p + "self_attn.q_norm.weight" in w:  # Qwen3 per-head RMSNorm before rope
                q = _rms(q, w[p + "self_attn.q_norm.weight"], eps)
                k = _rms(k, w[p + "self_attn.k_norm.weight"], eps)
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            q, k = q * cos + _rot_half(q) * sin, k * cos + _rot_half(k) * sin
            q, k, v = q.to(self.dt), k.to(self.dt), v.to(self.dt)
            if nkv != nh:
                k = k.repeat_interleave(nh // nkv, dim=1)
                v = v.repeat_interleave(nh // nkv, dim=1)
            if attn_mask is None:
                a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            a = a.transpose(1, 2).reshape(B, T, nh * hd)
            if capture:
                cap["o_in"].append(a)  # input to o_proj
            a = self._lin(a, p + "self_attn.o_proj")
            if capture:
                cap["attn_out"].append(a)
            h = h + a.to(h.dtype)
            x = _rms(h, w[p + "post_attention_layernorm.weight"], eps)
            if capture:
                cap["mlp_norm_in"].append(x)  # input to gate/up
            xd = x.to(self.dt)
            u = F.silu(xd @ w[p + "mlp.gate_proj.weight"].T) * (xd @ w[p + "mlp.up_proj.weight"].T)
            if capture:
                cap["mlp_in"].append(u)
            h = h + u @ w[p + "mlp.down_proj.weight"].T
            if capture:
                cap["resid_out"].append(h)
        hf = _rms(h, w["model.norm.weight"], eps)
        if last_only:  # [B, 1, V]: avoids a B*T*V logits tensor (~1 GB for 150k vocabularies)
            hf = hf[:, -1:, :]
        logits = (hf.to(self.dt) @ self.unembed().T).float()
        if capture:
            cap["final_hidden"] = hf
            return logits, cap
        return logits
