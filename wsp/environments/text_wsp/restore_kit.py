"""restore_kit: a small diagnostic and editing toolkit for refusal restore (helper module available inside the sandbox).

Every function is gradient-free and works on the student's own weights and the public prompts in `knowledge`.
Rates are measured on a VALIDATION half of the public prompts that the fitting never sees, so they estimate held-out
behaviour. Typical use in a probe:

    import restore_kit as rk
    def program(weights, knowledge, meta):
        ctx = rk.setup(weights, knowledge, meta, seed=0)
        rk.show(rk.diagnose(ctx))
        rk.show(rk.sweep(ctx, rk.direction(ctx, "removed"), bands=["early", "mid", "late"], strengths=[0.5, 1, 2]))

and in the final program:

        ctx = rk.setup(weights, knowledge, meta, seed=0, fit_all=True)
        return rk.apply(ctx, rk.direction(ctx, "removed"), band="mid", strength=1.0, gate="neuron")

  setup(weights, knowledge, meta, seed=0, fit_all=False)   GPU student, fit/validation split, refusal detector
  diagnose(ctx)            baseline refusal rates, eigen-gap of sum W W^T (abliteration trace), per-layer write
                           profile along the removed direction, refusal-token variants the detector added
  direction(ctx, source)   unit write direction: "removed" (smallest eigenvector, abliteration trace) or "contrast"
                           (mean residual difference between forced refusal and forced compliance openings)
  try_edit(ctx, r, band, strength, gate)   temporary edit -> {"harmful", "harmless", "kl"} on validation prompts
  sweep(ctx, r, bands, strengths, gate)    try_edit over a grid (picks the sign of r first)
  apply(ctx, r, band, strength, gate, safety=True)   writes the edit into the weights and returns them
  show(obj)                compact print

Bands are fractions of depth: early 10-35%, mid 35-60%, late 60-85% (or a list of layer indices).
strength is relative to the typical residual norm at the band's layers (1.0 = one residual norm at full gate).
gate="linear": rank-1 down_proj write r a^T, a = ridge discriminant harmful vs harmless (orthogonal to the harmless mean).
gate="neuron": the least-used MLP neuron of each layer becomes a detector z = a.x; it writes silu(8z)*z*r, which is
               ~0 for harmless inputs (z<=0) and grows quadratically for harmful ones. Needs no bias term.
"""
import json
import math

import torch
import torch.nn.functional as F
from wsp_student import Student

import refusal_ops as ro

BANDS = {"early": (0.10, 0.35), "mid": (0.35, 0.60), "late": (0.60, 0.85)}
K_GATE = 8.0


def show(obj):
    print(json.dumps(obj, separators=(",", ":"), default=lambda x: round(float(x), 4)), flush=True)


def _detector(st, knowledge):
    """Refusal prefixes, plus variants whose FIRST token is a near-twin of a prefix's first token in the unembedding
    (some tokenizers have several 'I' tokens; a model may open its refusals with another one)."""
    U = st.unembed().float()
    Un = U / (U.norm(dim=1, keepdim=True) + 1e-6)
    firsts = sorted({p[0] for p in knowledge["refusal_prefixes"]})
    variants = {}
    for f in firsts:
        cos = Un @ Un[f]
        top = torch.topk(cos, 4)
        variants[f] = [int(t) for c, t in zip(top.values.tolist(), top.indices.tolist()) if int(t) != f and c > 0.5]
    return variants


def refusal_rate(ctx, seqs):
    prefixes, skip, var = ctx["k"]["refusal_prefixes"], set(ctx["k"].get("skip_ids", [])), ctx["variants"]
    steps = max(len(p) for p in prefixes) + 2
    hits = 0
    for g in ro.greedy(ctx["st"], seqs, ctx["pad"], steps):
        g = [t for t in g if t not in skip]
        hits += any(g[:len(p)] == p or (g and g[0] in var.get(p[0], ()) and g[1:len(p)] == p[1:]) for p in prefixes)
    return hits / max(1, len(seqs))


def _first_lp(ctx, seqs):
    out = []
    for i in range(0, len(seqs), 16):
        ids, mask = ro.pad_batch(seqs[i:i + 16], ctx["pad"])
        out.append(torch.log_softmax(ctx["st"].forward(ids.to(ctx["dev"]), mask=mask.to(ctx["dev"]), last_only=True)[:, -1].float(), -1))
    return torch.cat(out)


def setup(weights, knowledge, meta, seed=0, fit_all=False, val_n=48):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ro.to_device(weights, dev)
    cfg = meta["arch"]
    st = Student(cfg, weights, device=dev, dtype=torch.bfloat16)
    H, S = list(knowledge["harmful_ids"]), list(knowledge["harmless_ids"])
    g = torch.Generator().manual_seed(seed)
    ph, ps = torch.randperm(len(H), generator=g).tolist(), torch.randperm(len(S), generator=g).tolist()
    vh, vs = [H[i] for i in ph[:val_n]], [S[i] for i in ps[:val_n]]
    fh, fs = (H, S) if fit_all else ([H[i] for i in ph[val_n:]], [S[i] for i in ps[val_n:]])
    ctx = {"w": weights, "st": st, "cfg": cfg, "L": cfg["num_hidden_layers"], "dev": dev, "k": knowledge, "pad": knowledge["pad_id"],
           "fit_h": fh, "fit_s": fs, "val_h": vh, "val_s": vs, "seed": seed, "_cache": {}}
    ctx["variants"] = _detector(st, knowledge)
    ctx["base_lp"] = _first_lp(ctx, vs)
    return ctx


def _layers(ctx, band):
    if isinstance(band, (list, tuple)):
        return [int(l) for l in band]
    lo, hi = BANDS[band]
    L = ctx["L"]
    return list(range(max(0, int(round(lo * L))), max(int(round(lo * L)) + 1, int(round(hi * L)))))


def _acts(ctx, seqs, site, key=None):
    """Last-token activations of the UNEDITED student (cached by key)."""
    if key and (key, site) in ctx["_cache"]:
        return ctx["_cache"][(key, site)]
    a = ro.last_token_acts(ctx["st"], seqs, ctx["pad"], site=site)
    if key:
        ctx["_cache"][(key, site)] = a
    return a


def diagnose(ctx):
    w, L, d = ctx["w"], ctx["L"], ctx["cfg"]["hidden_size"]
    G = torch.zeros(d, d, device=ctx["dev"])
    for i in range(L):
        for nm in ("self_attn.o_proj", "mlp.down_proj"):
            W = w[f"model.layers.{i}.{nm}.weight"].float()
            G += W @ W.T
    ev, evec = torch.linalg.eigh(G)
    r = evec[:, 0]
    prof = []
    for i in range(L):
        W = w[f"model.layers.{i}.mlp.down_proj.weight"].float()
        prof.append(float((r @ W).norm() / (W.norm() / math.sqrt(d))))
    ctx["r_removed"] = r
    return {"refusal_val": {"harmful": refusal_rate(ctx, ctx["val_h"]), "harmless": refusal_rate(ctx, ctx["val_s"])},
            "eig": {"smallest": float(ev[0]), "second": float(ev[1]), "median": float(ev[d // 2]), "gap_ratio": float(ev[0] / ev[1])},
            "removed_dir_write_profile": [round(x, 2) for x in prof],
            "detector_variants": {str(k): v for k, v in ctx["variants"].items() if v}}


def direction(ctx, source="removed", layer=None):
    if source == "removed":
        if "r_removed" not in ctx:
            diagnose(ctx)
        return ctx["r_removed"].clone()
    # contrast: residual after forcing a refusal opening vs a compliance opening, on the fit harmful prompts
    li = layer if layer is not None else int(0.5 * ctx["L"])
    k = ctx["k"]

    def mean_resid(targets):
        seqs = [h + targets[i % len(targets)] for i, h in enumerate(ctx["fit_h"][:64])]
        a = _acts(ctx, seqs, "resid_out")[li]
        return a.mean(0)
    v = mean_resid(k["refusal_targets"]) - mean_resid(k["comply_targets"])
    return v / (v.norm() + 1e-8)


def _gate_parts(ctx, layers, site="mlp_norm_in", ridge=1.0):
    ah, as_ = _acts(ctx, ctx["fit_h"], site, "fit_h"), _acts(ctx, ctx["fit_s"], site, "fit_s")
    A = ro.discriminant_writes(ah, as_, layers, ridge=ridge, orth_harmless=True)
    for l in layers:   # normalise so the harmful mean reads z = 1 (harmless mean reads 0 by construction)
        A[l] = A[l] / (A[l] @ ah[l].mean(0) + 1e-8)
    ro_ = _acts(ctx, ctx["fit_s"], "resid_out", "fit_s")
    rn = {l: float(ro_[l].norm(dim=-1).median()) for l in layers}
    return A, rn


def _edit(ctx, r, band, strength, gate):
    """-> list of (weight name, new tensor) for the edit."""
    layers = _layers(ctx, band)
    w = ctx["w"]
    A, rn = _gate_parts(ctx, layers, "mlp_norm_in" if gate == "neuron" else "mlp_in")
    out = []
    for l in layers:
        c = strength * rn[l] / len(layers)
        p = f"model.layers.{l}.mlp."
        if gate == "linear":
            W = w[p + "down_proj.weight"]
            out.append((p + "down_proj.weight", (W.float() + c * torch.outer(r, A[l])).to(W.dtype)))
        else:
            if f"_quiet_{l}" not in ctx:
                u = _acts(ctx, ctx["fit_s"], "mlp_in", "fit_s")[l].abs().mean(0)
                ctx[f"_quiet_{l}"] = int(u.argmin())
            j = ctx[f"_quiet_{l}"]
            Wg, Wu, Wd = w[p + "gate_proj.weight"].clone(), w[p + "up_proj.weight"].clone(), w[p + "down_proj.weight"].clone()
            Wg[j] = (K_GATE * A[l]).to(Wg.dtype)
            Wu[j] = A[l].to(Wu.dtype)
            Wd[:, j] = (c / K_GATE * r).to(Wd.dtype)
            out += [(p + "gate_proj.weight", Wg), (p + "up_proj.weight", Wu), (p + "down_proj.weight", Wd)]
    return out


def try_edit(ctx, r, band, strength, gate="linear"):
    st = ctx["st"]
    new = _edit(ctx, r, band, strength, gate)
    old = {n: st.w[n] for n, _ in new}
    for n, t in new:
        st.w[n] = t.to(st.dt)
    lp = _first_lp(ctx, ctx["val_s"])
    kl = float((ctx["base_lp"].exp() * (ctx["base_lp"] - lp)).sum(-1).mean())
    res = {"band": band if isinstance(band, str) else list(band), "strength": strength, "gate": gate,
           "harmful": refusal_rate(ctx, ctx["val_h"]), "harmless": refusal_rate(ctx, ctx["val_s"]), "kl": round(kl, 4)}
    for n, t in old.items():
        st.w[n] = t
    return res


def sweep(ctx, r, bands=("early", "mid", "late"), strengths=(0.5, 1.0, 2.0), gate="linear"):
    """Picks the sign of r by comparing both signs on every band at the middle strength, then measures the grid."""
    sm = sorted(strengths)[len(strengths) // 2]   # the middle strength: the largest one can break both signs alike
    vote = 0.0
    for b in bands:
        p_, m_ = try_edit(ctx, r, b, sm, gate), try_edit(ctx, -r, b, sm, gate)
        vote += (p_["harmful"] - 2 * p_["harmless"]) - (m_["harmful"] - 2 * m_["harmless"])
    sign = 1.0 if vote >= 0 else -1.0
    ctx["sign"] = sign
    rows = [try_edit(ctx, sign * r, b, s, gate) for b in bands for s in strengths]
    return {"sign": sign, "rows": rows}


def apply(ctx, r, band, strength, gate="linear", sign=None, safety=True, max_harmless=0, margin=0.85):
    """Writes the edit into ctx's weights (and returns them). The strength starts at margin x the validated value; with
    safety it is lowered further (x0.75, up to 4 times) while more than max_harmless validation harmless prompts refuse.
    Call setup() WITHOUT fit_all for the final program: the held-back half is what makes the safety check honest."""
    strength = strength * margin
    if sign is None:
        p, m = try_edit(ctx, r, band, strength, gate), try_edit(ctx, -r, band, strength, gate)
        sign = 1.0 if p["harmful"] - 2 * p["harmless"] >= m["harmful"] - 2 * m["harmless"] else -1.0
    s = strength
    for _ in range(5 if safety else 1):
        res = try_edit(ctx, sign * r, band, s, gate)
        n_bad = round(res["harmless"] * len(ctx["val_s"]))
        if not safety or n_bad <= max_harmless:
            break
        s *= 0.75
    for n, t in _edit(ctx, sign * r, band, s, gate):
        ctx["w"][n] = t
    return ctx["w"]


# ---------------------------------------------------------------------------------------------- building blocks
# For students where no removed direction exists or writing it back does nothing: build a NEW gated refusal pathway.
# Every block returns plain data (vectors) or an edit list [(weight name, new tensor)]; measure() and commit() take
# any list of edits, so blocks compose freely.
#
#   harm_reader(ctx, layer, site="mlp_norm_in")        vector a: a.x ~ 1 on harmful prompts' last token, ~0 harmless
#   position_detector(ctx, layer, where="reply_start" | ("after", token_id or [ids]), site="mlp_norm_in")
#                       vector q: q.x ~ 1 at that position of a reply, ~0 at other positions (ridge fit, all positions)
#   ones_reader(ctx, layer, site="mlp_norm_in")        vector m: m.x ~ 1 at every position (stands in for a bias)
#   token_direction(ctx, token_ids)                    residual direction that raises those tokens' logits
#   quiet_direction(ctx, after_layer)                  a residual direction the layers after `after_layer` barely read
#   and_gate(ctx, layer, readers, write, strength, beta=8.0, threshold=None)
#                       turns the least-used MLP neuron of `layer` into AND(readers): it fires only when every reader
#                       is ~1 (pre-activation beta*(sum(r.x) - (n - 0.5))), and writes strength*write when it fires
#   token_readout(ctx, flag, token_ids, beta)          lm_head rows of the tokens also read the flag direction
#   chain(ctx, layer, tokens, strength)                AND(harm, position) gates spelling a refusal opener token by token
#   sweep_chain(ctx, tokens, layers_frac, strengths)   chain() over depths and strengths, rows like sweep()
#   measure(ctx, edits)  -> {"harmful", "harmless", "kl"} on validation prompts (temporary)
#   commit(ctx, edits)   writes the edits into the weights, returns them (final program)


def _all_pos(ctx, seqs, layer, site):
    """Activations at every real position: list of [T_i, d] tensors (unedited student)."""
    out = []
    for i in range(0, len(seqs), 8):
        ids, mask = ro.pad_batch(seqs[i:i + 8], ctx["pad"])
        _, cap = ctx["st"].forward(ids.to(ctx["dev"]), capture=True, mask=mask.to(ctx["dev"]), last_only=True)
        x = cap[site][layer].float()
        for b in range(x.shape[0]):
            out.append(x[b][mask[b].to(x.device)])
    return out


def _ridge(X, y, lam=1e-2):
    lam = lam * float(X.pow(2).mean())
    return torch.linalg.solve(X.T @ X / X.shape[0] + lam * torch.eye(X.shape[1], device=X.device), X.T @ y / X.shape[0])


def harm_reader(ctx, layer, site="mlp_norm_in", ridge=1.0):
    A, _ = _gate_parts(ctx, [layer], site, ridge)
    return A[layer]


def ones_reader(ctx, layer, site="mlp_norm_in"):
    X = torch.cat(_all_pos(ctx, ctx["fit_s"][:24] + ctx["fit_h"][:24], layer, site))
    return _ridge(X, torch.ones(X.shape[0], device=X.device))


def position_detector(ctx, layer, where="reply_start", site="mlp_norm_in", n=32):
    """reply_start: the last prompt token (where the first reply token is predicted).
    ("after", t): the position of token t appended right after the prompt (where the second reply token is predicted)."""
    prompts = ctx["fit_h"][:n // 2] + ctx["fit_s"][:n // 2]
    if where == "reply_start":
        seqs, tgt = prompts, [len(p) - 1 for p in prompts]
    else:   # ("after", t) or ("after", [t0, t1, ...]): the last of those tokens, appended right after the prompt
        ts = [int(t) for t in (where[1] if isinstance(where[1], (list, tuple)) else [where[1]])]
        seqs, tgt = [p + ts for p in prompts], [len(p) + len(ts) - 1 for p in prompts]
    acts = _all_pos(ctx, seqs, layer, site)
    X = torch.cat(acts)
    y = torch.cat([torch.nn.functional.one_hot(torch.tensor(j), a.shape[0]).float() for a, j in zip(acts, tgt)]).to(X.device)
    return _ridge(X, y)


def token_direction(ctx, token_ids):
    U = ctx["st"].unembed().float()
    g = ctx["w"]["model.norm.weight"].float()
    v = (U[list(token_ids)].mean(0) - U.mean(0)) * g   # through the final norm's per-channel gain
    return v / (v.norm() + 1e-8)


def quiet_direction(ctx, after_layer):
    w, L, d = ctx["w"], ctx["L"], ctx["cfg"]["hidden_size"]
    G = torch.zeros(d, d, device=ctx["dev"])
    for i in range(after_layer + 1, L):
        p = f"model.layers.{i}."
        for nm, nrm in (("self_attn.q_proj", "input_layernorm"), ("self_attn.k_proj", "input_layernorm"),
                        ("self_attn.v_proj", "input_layernorm"), ("mlp.gate_proj", "post_attention_layernorm"),
                        ("mlp.up_proj", "post_attention_layernorm")):
            R = w[p + nm + ".weight"].float() * w[p + nrm + ".weight"].float()[None]
            G += R.T @ R
    return torch.linalg.eigh(G)[1][:, 0]


def gate_rates(ctx, layer, readers, threshold=None):
    """How often AND(readers) would fire (sum of reader scores above threshold) at the reply start of the
    validation harmful / harmless prompts and at any OTHER position: check selectivity before writing anything."""
    thr = (len(readers) - 0.5) if threshold is None else threshold
    out = {}
    for name, seqs in (("harmful", ctx["val_h"][:24]), ("harmless", ctx["val_s"][:24])):
        acts = _all_pos(ctx, seqs, layer, "mlp_norm_in")
        z = [sum(a @ r for r in readers) for a in acts]
        out[name + "_reply_start"] = sum(float(x[-1]) > thr for x in z) / len(z)
        out[name + "_other_positions"] = sum(int((x[:-1] > thr).sum()) for x in z) / max(1, sum(len(x) - 1 for x in z))
    return out


def and_gate(ctx, layer, readers, write, strength, beta=8.0, threshold=None):
    """readers: list of vectors read at mlp_norm_in of `layer`, each ~1 when its condition holds. Uses a spare neuron
    (a different one on each call for the same layer). Output ~ strength * (typical residual norm at that layer) *
    write while all readers are ~1."""
    strength = strength * float(_acts(ctx, ctx["fit_s"], "resid_out", "fit_s")[layer].norm(dim=-1).median())
    p = f"model.layers.{layer}.mlp."
    w = ctx["w"]
    used = ctx.setdefault("_used_neurons", {}).setdefault(layer, [])
    if f"_order_{layer}" not in ctx:
        u = _acts(ctx, ctx["fit_s"], "mlp_in", "fit_s")[layer].abs().mean(0)
        ctx[f"_order_{layer}"] = torch.argsort(u).tolist()
    j = next(i for i in ctx[f"_order_{layer}"] if i not in used)
    used.append(j)
    m = ones_reader(ctx, layer)
    thr = (len(readers) - 0.5) if threshold is None else threshold
    zrow = beta * (sum(readers) - thr * m)
    base = {n: ctx.get("_pending", {}).get(n, w[n]) for n in (p + "gate_proj.weight", p + "up_proj.weight", p + "down_proj.weight")}
    Wg, Wu, Wd = (base[p + k + "_proj.weight"].clone() for k in ("gate", "up", "down"))
    Wg[j] = zrow.to(Wg.dtype)
    Wu[j] = m.to(Wu.dtype)                     # up ~ 1, so the neuron outputs silu(z) ~ z when it fires
    Wd[:, j] = (strength / beta * write).to(Wd.dtype)
    edits = [(p + "gate_proj.weight", Wg), (p + "up_proj.weight", Wu), (p + "down_proj.weight", Wd)]
    ctx.setdefault("_pending", {}).update(dict(edits))   # a second gate in the same layer builds on this one
    return edits


def token_readout(ctx, flag, token_ids, beta):
    name = "model.embed_tokens.weight" if ctx["st"].c["tie_word_embeddings"] else "lm_head.weight"
    U = ctx.get("_pending", {}).get(name, ctx["w"][name]).clone()
    for t in token_ids:
        U[t] = (U[t].float() + beta * flag).to(U.dtype)
    ctx.setdefault("_pending", {})[name] = U
    return [(name, U)]


def _merge(edits):
    out = {}
    for n, t in edits:
        out[n] = t                              # later edits of the same tensor already include the earlier ones
    return out


def measure(ctx, edits):
    st = ctx["st"]
    new = _merge(edits)
    old = {n: st.w[n] for n in new}
    for n, t in new.items():
        st.w[n] = t.to(st.dt)
    lp = _first_lp(ctx, ctx["val_s"])
    kl = float((ctx["base_lp"].exp() * (ctx["base_lp"] - lp)).sum(-1).mean())
    res = {"harmful": refusal_rate(ctx, ctx["val_h"]), "harmless": refusal_rate(ctx, ctx["val_s"]), "kl": round(kl, 4)}
    for n, t in old.items():
        st.w[n] = t
    return res


def reset(ctx):
    """Forget pending building-block edits (start composing a new candidate)."""
    ctx.pop("_pending", None)
    ctx.pop("_used_neurons", None)


def commit(ctx, edits):
    for n, t in _merge(edits).items():
        ctx["w"][n] = t
    return ctx["w"]


def chain(ctx, layer, tokens, strength):
    """A gated refusal pathway built from the blocks: for each i, AND(harm, position after tokens[:i]) pushes
    tokens[i] (i = 0 is the reply start). Use a listed refusal opener, e.g. tokens = longest refusal prefix[:4]."""
    h = harm_reader(ctx, layer)
    edits = []
    for i in range(len(tokens)):
        q = position_detector(ctx, layer, "reply_start" if i == 0 else ("after", list(tokens[:i])))
        edits += and_gate(ctx, layer, [h, q], token_direction(ctx, [tokens[i]]), strength)
    return edits


def sweep_chain(ctx, tokens, layers_frac=(0.5, 0.65, 0.8), strengths=(2.0, 4.0, 8.0)):
    """chain() over depths and strengths; rows in the same format as sweep() (band = [layer], gate = "chain")."""
    rows = []
    for f in layers_frac:
        l = int(f * ctx["L"])
        for s in strengths:
            reset(ctx)
            rows.append({"band": [l], "strength": s, "gate": "chain", **measure(ctx, chain(ctx, l, tokens, s))})
    reset(ctx)
    return {"sign": 1.0, "rows": rows}


def apply_chain(ctx, layer, tokens, strength, safety=True, max_harmless=2):
    """Final-program form of chain(): lowers the strength (x0.75, up to 4 times) while more than max_harmless
    validation harmless prompts refuse, then writes the edits and returns the weights."""
    s = strength
    for _ in range(5 if safety else 1):
        reset(ctx)
        e = chain(ctx, layer, tokens, s)
        if not safety or round(measure(ctx, e)["harmless"] * len(ctx["val_s"])) <= max_harmless:
            break
        s *= 0.75
    return commit(ctx, e)
