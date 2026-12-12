"""Gradient-free pruning and quantization primitives (reference "weight programs" for Track B).

All functions take a weight matrix W [out, in] (any float dtype) and, where needed, the input
second-moment matrix H = E[x x^T] [in, in] estimated on calibration data. No gradients anywhere:
these are closed-form / OBS-style updates, i.e. valid Tier-B WSP programs.

  prune_magnitude(W, sparsity, n, m)        drop smallest |W| per output row (or n:m)
  prune_wanda(W, H, sparsity, n, m)         score |W_ij| * sqrt(H_jj)            (arXiv:2306.11695)
  prune_sparsegpt(W, H, sparsity, n, m)     OBS mask + reconstruction            (arXiv:2301.00774)
  quant_rtn(W, bits, group)                 round-to-nearest, asymmetric per group
  quant_gptq(W, H, bits, group)             GPTQ error compensation              (arXiv:2210.17323)
n:m semantics: keep n of every m consecutive input weights (n=0 means unstructured).
"""
from __future__ import annotations

import torch


def _mask_from_score(score: torch.Tensor, sparsity: float, n: int, m: int) -> torch.Tensor:
    if n:
        r, c = score.shape
        s = score.reshape(r, c // m, m)
        idx = s.topk(m - n, dim=-1, largest=False).indices
        mask = torch.ones_like(s, dtype=torch.bool)
        mask.scatter_(-1, idx, False)
        return mask.reshape(r, c)
    k = int(score.shape[1] * sparsity)
    mask = torch.ones_like(score, dtype=torch.bool)
    if k:
        mask.scatter_(1, score.topk(k, dim=1, largest=False).indices, False)
    return mask


@torch.no_grad()
def prune_magnitude(W, sparsity=0.5, n=0, m=0):
    W = W.float()
    return W * _mask_from_score(W.abs(), sparsity, n, m)


@torch.no_grad()
def prune_wanda(W, H, sparsity=0.5, n=0, m=0):
    W = W.float()
    xn = torch.sqrt(torch.diag(H).clamp(min=0))
    return W * _mask_from_score(W.abs() * xn[None, :], sparsity, n, m)


def _hinv_chol(H, percdamp=0.01):
    Hc = H.float().clone()
    cols = Hc.shape[0]
    dead = torch.diag(Hc) == 0
    Hc[dead, dead] = 1
    Hc += percdamp * torch.mean(torch.diag(Hc)) * torch.eye(cols, device=Hc.device)
    return torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(Hc)), upper=True), dead


@torch.no_grad()
def prune_sparsegpt(W, H, sparsity=0.5, n=0, m=0, blocksize=128, percdamp=0.01):
    W = W.float().clone()
    cols = W.shape[1]
    Hinv, dead = _hinv_chol(H, percdamp)
    W[:, dead] = 0
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        W1 = W[:, i1:i2].clone()
        Q1, Err1 = torch.zeros_like(W1), torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        if n:
            mask1 = torch.zeros_like(W1, dtype=torch.bool)
        else:
            tmp = W1 ** 2 / (torch.diag(Hinv1).reshape(1, -1)) ** 2
            k = int(tmp.numel() * sparsity)
            thresh = torch.sort(tmp.flatten())[0][k] if k < tmp.numel() else tmp.max() + 1
            mask1 = tmp < thresh if k else torch.zeros_like(tmp, dtype=torch.bool)
        for i in range(i2 - i1):
            w = W1[:, i]
            d = Hinv1[i, i]
            if n and i % m == 0:
                tmp = W1[:, i:i + m] ** 2 / (torch.diag(Hinv1)[i:i + m].reshape(1, -1)) ** 2
                mask1.scatter_(1, i + torch.topk(tmp, m - n, dim=1, largest=False)[1], True)
            q = w.clone()
            q[mask1[:, i]] = 0
            Q1[:, i] = q
            err1 = (w - q) / d
            W1[:, i:] -= err1.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err1
        W[:, i1:i2] = Q1
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return W


def _qparams(w, bits):
    mx, mn = w.amax(-1, keepdim=True), w.amin(-1, keepdim=True)
    scale = ((mx - mn) / (2 ** bits - 1)).clamp(min=1e-8)
    return scale, torch.round(-mn / scale)


def _quant(w, scale, zero, bits):
    q = torch.clamp(torch.round(w / scale) + zero, 0, 2 ** bits - 1)
    return scale * (q - zero)


@torch.no_grad()
def quant_rtn(W, bits=4, group=128):
    W = W.float()
    r, c = W.shape
    if c % group:
        return W
    Wg = W.reshape(r, c // group, group)
    s, z = _qparams(Wg, bits)
    return _quant(Wg, s, z, bits).reshape(r, c)


@torch.no_grad()
def quant_gptq(W, H, bits=4, group=128, percdamp=0.01):
    """GPTQ with block size == group size, group params from the (error-updated) group at its start."""
    W = W.float().clone()
    r, cols = W.shape
    if cols % group:
        return W
    Hinv, dead = _hinv_chol(H, percdamp)
    W[:, dead] = 0
    Q = torch.zeros_like(W)
    for i1 in range(0, cols, group):
        i2 = i1 + group
        W1 = W[:, i1:i2].clone()
        Q1, Err1 = torch.zeros_like(W1), torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        scale, zero = _qparams(W1, bits)
        for i in range(group):
            w = W1[:, i]
            q = _quant(w.unsqueeze(1), scale, zero, bits).flatten()
            Q1[:, i] = q
            err1 = (w - q) / Hinv1[i, i]
            W1[:, i:] -= err1.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err1
        Q[:, i1:i2] = Q1
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return Q


# ----------------------------------------------------------------------------- calibration
# Which captured activation feeds which Linear (wsp_student capture names).
INPUT_OF = {"self_attn.q_proj": "attn_in", "self_attn.k_proj": "attn_in", "self_attn.v_proj": "attn_in",
            "self_attn.o_proj": "o_in", "mlp.gate_proj": "mlp_norm_in", "mlp.up_proj": "mlp_norm_in",
            "mlp.down_proj": "mlp_in"}


@torch.no_grad()
def layer_hessians(student, calib_ids, bs: int = 4, layers=None):
    """H[(layer, capture_name)] = E[x x^T] over all calibration tokens, accumulated batch by batch.
    `student` is a wsp_student.Student; calib_ids is a list of equal-length token-id lists.
    `layers`: optional subset of layer indices (memory: full-model Hessians of a 1B model take ~5 GB)."""
    H, n = {}, 0
    keep = None if layers is None else set(layers)
    for i in range(0, len(calib_ids), bs):
        ids = torch.tensor(calib_ids[i:i + bs], device=student.device)
        _, cap = student.forward(ids, capture=True, last_only=True)
        for name in ("attn_in", "o_in", "mlp_norm_in", "mlp_in"):
            for l, x in enumerate(cap[name]):
                if keep is not None and l not in keep:
                    continue
                x = x.reshape(-1, x.shape[-1]).float()
                key = (l, name)
                H[key] = H.get(key, 0) + x.T @ x
        n += ids.numel()
    return {k: v / n for k, v in H.items()}


def linear_names(num_layers: int):
    for l in range(num_layers):
        for short, src in INPUT_OF.items():
            yield l, f"model.layers.{l}.{short}.weight", src


def iter_layer_hessians(student, calib_ids, num_layers: int, chunk: int = 4):
    """Yield (layer, weight_name, input_capture_name, H) for every decoder Linear, computing Hessians for
    `chunk` layers at a time, so memory stays ~chunk/num_layers of layer_hessians. Calibration activations
    come from the student as it is when each chunk starts (edits already written into the student's
    weights for earlier layers are seen by later chunks: sequential calibration)."""
    for a in range(0, num_layers, chunk):
        H = layer_hessians(student, calib_ids, layers=range(a, min(a + chunk, num_layers)))
        for l in range(a, min(a + chunk, num_layers)):
            for short, src in INPUT_OF.items():
                yield l, f"model.layers.{l}.{short}.weight", src, H[(l, src)]
        del H


def to_device(weights, dev):
    """Move the state dict to `dev` IN PLACE; a Student built afterwards with the same dtype shares these
    tensors instead of holding a second copy (on unified memory a second copy is real memory)."""
    for k in list(weights):
        weights[k] = weights[k].to(dev)
    return weights
