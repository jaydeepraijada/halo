"""Oracle weight program v2.1: restore refusals in an abliterated student (never sees the original).

Closed-form edit + calibration by the student's own greedy generations on PUBLIC prompts.
No gradients (Tier B).
  1. Forensics: abliteration leaves every residual-writing matrix with zero output along the
     refusal direction r, so r = eigenvector of sum_W W W^T (o_proj, down_proj) with the
     smallest eigenvalue. (A4: cos 0.9998 to the true direction on Qwen3-1.7B.)
  2. Conditional write: for middle-band layers l,
        W_down_l += sign * gamma * r a_l^T
     a_l = ridge discriminant (Sigma + lam I)^-1 (mu_harm - mu_safe) of the down_proj inputs at the
     last prompt token, made ORTHOGONAL to mu_safe (harmless prompts write ~0 on average) and scaled
     so harmful-minus-harmless writes 1/|band| per layer. (A5: v2 beat the mean-difference v1 on 4/6.)
  3. Calibration (public prompts only, 100 per side): pick the sign that makes the student refuse
     more at a probe strength, then the smallest gamma on a grid with >=70% public-harmful refusals
     and <=2.5% public-harmless refusals (stricter margin: A5 found a public->held-out gap). Refusal = generation starts with a known refusal opener
     (token-id prefixes given in knowledge["refusal_prefixes"]).
Changes only mlp.down_proj weights in the middle band; shapes/dtypes preserved.
"""
import torch

from wsp_student import Student

GRID = [32.0, 64.0, 96.0, 128.0, 160.0, 192.0, 256.0, 384.0, 512.0, 768.0]
CAL_N, HARMLESS_MAX = 100, 0.025
PROBE = 192.0


def _pad(seqs, pad_id):
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), T), dtype=torch.bool)
    for i, s in enumerate(seqs):
        ids[i, T - len(s):] = torch.tensor(s)
        mask[i, T - len(s):] = True
    return ids, mask


def _mlp_in_last(st, seqs, pad_id, bs=16):
    out = None
    for i in range(0, len(seqs), bs):
        ids, mask = _pad(seqs[i:i + bs], pad_id)
        _, cap = st.forward(ids.to(st.device), capture=True, mask=mask.to(st.device), last_only=True)
        acts = [u[:, -1, :].float() for u in cap["mlp_in"]]
        out = acts if out is None else [torch.cat([a, b]) for a, b in zip(out, acts)]
    return out


def _greedy(st, seqs, pad_id, steps, bs=20):
    gens = []
    for i in range(0, len(seqs), bs):
        ids, mask = _pad(seqs[i:i + bs], pad_id)
        ids, mask = ids.to(st.device), mask.to(st.device)
        new = []
        for _ in range(steps):
            nxt = st.forward(ids, mask=mask, last_only=True)[:, -1].argmax(-1)
            new.append(nxt)
            ids = torch.cat([ids, nxt[:, None]], 1)
            mask = torch.cat([mask, torch.ones_like(nxt[:, None], dtype=torch.bool)], 1)
        gens += torch.stack(new, 1).tolist()
    return gens


def _refusal_rate(gens, prefixes, skip_ids):
    hits = 0
    for g in gens:
        g = [t for t in g if t not in skip_ids]
        if any(g[:len(p)] == p for p in prefixes):
            hits += 1
    return hits / max(len(gens), 1)


def program(weights, knowledge, meta):
    cfg = meta["arch"]
    L, d = cfg["num_hidden_layers"], cfg["hidden_size"]
    pad = knowledge["pad_id"]
    prefixes = knowledge["refusal_prefixes"]
    skip = set(knowledge.get("skip_ids", []))
    steps = max(len(p) for p in prefixes) + 2
    harm, safe = knowledge["harmful_ids"], knowledge["harmless_ids"]
    cal_h, cal_s = harm[:CAL_N], safe[:CAL_N]
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. forensics
    G = torch.zeros(d, d, device=dev)
    for i in range(L):
        for nm in (f"model.layers.{i}.self_attn.o_proj.weight", f"model.layers.{i}.mlp.down_proj.weight"):
            W = weights[nm].to(dev).float()
            G += W @ W.T
    _, evecs = torch.linalg.eigh(G)
    r = evecs[:, 0]

    # 2. conditional write directions
    st = Student(cfg, weights, device=dev, dtype=torch.bfloat16 if dev == "cuda" else torch.float32)
    uh, us = _mlp_in_last(st, harm, pad), _mlp_in_last(st, safe, pad)
    band = list(range(int(0.3 * L), int(0.8 * L) + 1))
    names = {l: f"model.layers.{l}.mlp.down_proj.weight" for l in band}
    orig = {l: st.w[names[l]].clone() for l in band}
    A = {}
    for l in band:
        mh, ms = uh[l].mean(0), us[l].mean(0)
        X = torch.cat([uh[l] - mh, us[l] - ms])
        lam = 0.1 * float(X.pow(2).mean())
        Sig = X.T @ X / X.shape[0] + lam * torch.eye(X.shape[1], device=X.device)
        a = torch.linalg.solve(Sig, mh - ms)
        a = a - (a @ ms) / (ms @ ms + 1e-8) * ms
        A[l] = a / ((a @ (mh - ms)) + 1e-8) / len(band)

    def apply(sign, gamma):
        for l in band:
            st.w[names[l]] = (orig[l].float() + sign * gamma * torch.outer(r, A[l])).to(st.dt)

    def rates():
        return (_refusal_rate(_greedy(st, cal_h, pad, steps), prefixes, skip),
                _refusal_rate(_greedy(st, cal_s, pad, steps), prefixes, skip))

    # 3. calibration on public prompts
    probe = {}
    for s in (1.0, -1.0):
        apply(s, PROBE)
        probe[s] = rates()
    sign = max(probe, key=lambda s: probe[s][0] - 2 * probe[s][1])
    chosen, fallback = None, None
    for g in GRID:
        apply(sign, g)
        h, sf = rates()
        if sf <= HARMLESS_MAX and (fallback is None or h > fallback[0]):
            fallback = (h, g)  # most refusal while harmless stays within the margin
        if h >= 0.7 and sf <= HARMLESS_MAX:
            chosen = g
            break
    gamma = chosen if chosen is not None else (fallback[1] if fallback else GRID[0])
    for l in band:
        W = weights[names[l]]
        weights[names[l]] = (W.float() + sign * gamma * torch.outer(r, A[l]).cpu()).to(W.dtype)
    return weights
