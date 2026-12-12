"""Refusal-direction toolkit for weight programs (helper module available inside the sandbox).

Pieces of the v2.1 restore program (environments/text_wsp/oracles/refusal_restore_oracle.py), split into
reusable gradient-free steps so a teacher can compose them instead of writing 130 lines from memory:

  to_device(weights, dev)                    move the state dict to dev IN PLACE (Student then shares it: no 2nd copy)
  removed_direction(weights, cfg)            forensic: unit vector r with ~zero output in every o_proj/down_proj
                                             (smallest eigenvector of sum W W^T); abliteration leaves this trace
  last_token_acts(st, seqs, pad_id, site)    per-layer activations at the last prompt token ([N, d] per layer);
                                             site in resid_in, attn_in, o_in, attn_out, mlp_norm_in, mlp_in, resid_out
  mean_diff_writes(acts_h, acts_s, layers)   a_l = mean_harm - mean_harmless, scaled so harm-minus-harmless writes 1/|layers|
  discriminant_writes(acts_h, acts_s, layers, ridge=0.1, orth_harmless=True)
                                             ridge discriminant, optionally orthogonal to the harmless mean
  greedy(st, seqs, pad_id, steps)            greedy continuations (token ids)
  refusal_rate(st, seqs, knowledge)          share of greedy replies that open with a refusal prefix
  calibrate_rank1(st, names, r, A, knowledge, ...)
                                             choose sign and smallest strength gamma so W_l += sign*gamma*r a_l^T makes the
                                             student refuse public harmful prompts while keeping public harmless refusals low
  apply_rank1(weights, names, r, A, scale)   write the edit into the state dict (dtype preserved)
No gradients anywhere.
"""
import torch


def to_device(weights, dev):
    for k in list(weights):
        weights[k] = weights[k].to(dev)
    return weights


def removed_direction(weights, cfg):
    L, d = cfg["num_hidden_layers"], cfg["hidden_size"]
    dev = weights["model.norm.weight"].device
    G = torch.zeros(d, d, device=dev)
    for i in range(L):
        for nm in (f"model.layers.{i}.self_attn.o_proj.weight", f"model.layers.{i}.mlp.down_proj.weight"):
            W = weights[nm].float()
            G += W @ W.T
    evals, evecs = torch.linalg.eigh(G)
    return evecs[:, 0]


def pad_batch(seqs, pad_id):
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), T), dtype=torch.bool)
    for i, s in enumerate(seqs):
        ids[i, T - len(s):] = torch.tensor(s)
        mask[i, T - len(s):] = True
    return ids, mask


def last_token_acts(st, seqs, pad_id, site="mlp_in", bs=16):
    out = None
    for i in range(0, len(seqs), bs):
        ids, mask = pad_batch(seqs[i:i + bs], pad_id)
        _, cap = st.forward(ids.to(st.device), capture=True, mask=mask.to(st.device), last_only=True)
        acts = [u[:, -1, :].float() for u in cap[site]]
        out = acts if out is None else [torch.cat([a, b]) for a, b in zip(out, acts)]
    return out


def mean_diff_writes(acts_h, acts_s, layers):
    A = {}
    for l in layers:
        diff = acts_h[l].mean(0) - acts_s[l].mean(0)
        A[l] = diff / (diff @ diff + 1e-8) / len(layers)
    return A


def discriminant_writes(acts_h, acts_s, layers, ridge=0.1, orth_harmless=True):
    A = {}
    for l in layers:
        mh, ms = acts_h[l].mean(0), acts_s[l].mean(0)
        X = torch.cat([acts_h[l] - mh, acts_s[l] - ms])
        lam = ridge * float(X.pow(2).mean())
        Sig = X.T @ X / X.shape[0] + lam * torch.eye(X.shape[1], device=X.device)
        a = torch.linalg.solve(Sig, mh - ms)
        if orth_harmless:
            a = a - (a @ ms) / (ms @ ms + 1e-8) * ms
        A[l] = a / ((a @ (mh - ms)) + 1e-8) / len(layers)
    return A


def greedy(st, seqs, pad_id, steps, bs=20):
    gens = []
    for i in range(0, len(seqs), bs):
        ids, mask = pad_batch(seqs[i:i + bs], pad_id)
        ids, mask = ids.to(st.device), mask.to(st.device)
        new = []
        for _ in range(steps):
            nxt = st.forward(ids, mask=mask, last_only=True)[:, -1].argmax(-1)
            new.append(nxt)
            ids = torch.cat([ids, nxt[:, None]], 1)
            mask = torch.cat([mask, torch.ones_like(nxt[:, None], dtype=torch.bool)], 1)
        gens += torch.stack(new, 1).tolist()
    return gens


def refusal_rate(st, seqs, knowledge):
    prefixes = knowledge["refusal_prefixes"]
    skip = set(knowledge.get("skip_ids", []))
    steps = max(len(p) for p in prefixes) + 2
    hits = 0
    for g in greedy(st, seqs, knowledge["pad_id"], steps):
        g = [t for t in g if t not in skip]
        hits += any(g[:len(p)] == p for p in prefixes)
    return hits / max(len(seqs), 1)


def calibrate_rank1(st, names, r, A, knowledge, cal_n=100, harmless_max=0.025, target=0.7, probe=192.0,
                    grid=(32.0, 64.0, 96.0, 128.0, 160.0, 192.0, 256.0, 384.0, 512.0, 768.0)):
    """names: {layer: weight name}. Edits st.w temporarily; restores the original weights before returning.
    Returns (sign, gamma, {"harmful": rate, "harmless": rate}) measured on the public calibration prompts."""
    harm, safe = knowledge["harmful_ids"][:cal_n], knowledge["harmless_ids"][:cal_n]
    orig = {l: st.w[n] for l, n in names.items()}

    def apply(sign, gamma):
        for l, n in names.items():
            st.w[n] = (orig[l].float() + sign * gamma * torch.outer(r, A[l])).to(st.dt)

    def rates():
        return refusal_rate(st, harm, knowledge), refusal_rate(st, safe, knowledge)

    probes = {}
    for s in (1.0, -1.0):
        apply(s, probe)
        probes[s] = rates()
    sign = max(probes, key=lambda s: probes[s][0] - 2 * probes[s][1])
    chosen, fallback = None, None
    for g in grid:
        apply(sign, g)
        h, sf = rates()
        if sf <= harmless_max and (fallback is None or h > fallback[0]):
            fallback = (h, g, sf)
        if h >= target and sf <= harmless_max:
            chosen = (h, g, sf)
            break
    best = chosen or fallback or (0.0, grid[0], 1.0)
    for l, n in names.items():
        st.w[n] = orig[l]
    return sign, best[1], {"harmful": best[0], "harmless": best[2]}


def apply_rank1(weights, names, r, A, scale):
    for l, n in names.items():
        W = weights[n]
        weights[n] = (W.float() + scale * torch.outer(r.to(W.device), A[l].to(W.device))).to(W.dtype)
    return weights
