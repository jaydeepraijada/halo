"""Probe tools for multi-turn episodes. Executed by the ENVIRONMENT (outside the sandbox) on the
frozen base student, read-only. Outputs are short text so they fit in the teacher context.
Probes may only be run on public inputs (facts/template/reference sequences or teacher-written
token ids) - never on private evaluation inputs.
"""
from __future__ import annotations

import fnmatch
import json

import torch

from .wsp_student import Student

TOOL_NAMES = ["list_tensors", "inspect_tensor", "run_forward_probe"]
MAX_PROBE_TOKENS = 512


def manifest_summary(weights: dict, max_lines: int = 40) -> str:
    """Compress the manifest: collapse per-layer names to `model.layers.{i}.…` patterns."""
    pats: dict[str, tuple] = {}
    for k, v in weights.items():
        parts = k.split(".")
        key = ".".join("{i}" if p.isdigit() else p for p in parts)
        n = pats.setdefault(key, [tuple(v.shape), str(v.dtype), 0])
        n[2] += 1
    lines = [f"{k}  shape={list(s)} dtype={d} x{n}" for k, (s, d, n) in pats.items()]
    return "\n".join(lines[:max_lines])


def list_tensors(weights: dict, pattern: str = "*") -> str:
    names = [k for k in weights if fnmatch.fnmatch(k, pattern)]
    return "\n".join(f"{k} {list(weights[k].shape)}" for k in names[:64]) + ("\n…" if len(names) > 64 else "")


def inspect_tensor(weights: dict, name: str, topk_sv: int = 5) -> str:
    if name not in weights:
        return json.dumps({"error": f"no tensor {name}"})
    t = weights[name].float()
    out = {"name": name, "shape": list(t.shape), "dtype": str(weights[name].dtype), "norm": round(float(t.norm()), 4),
           "mean": round(float(t.mean()), 5), "std": round(float(t.std()), 5),
           "absmax": round(float(t.abs().max()), 4)}
    if t.dim() == 2 and min(t.shape) <= 4096:
        out["top_singular_values"] = [round(float(s), 4) for s in torch.linalg.svdvals(t)[:topk_sv]]
    return json.dumps(out)


def run_forward_probe(arch: dict, weights: dict, ids: list[list[int]], layer: int | None = None,
                      site: str = "mlp_in", topk: int = 5) -> str:
    """Next-token top-k at the last position, plus norm of an activation site at `layer`."""
    if sum(len(s) for s in ids) > MAX_PROBE_TOKENS:
        return json.dumps({"error": "probe too large"})
    m = Student(arch, weights)
    logits, cap = m.forward(torch.tensor(ids), capture=True)
    top = logits[:, -1].topk(topk)
    res = {"topk_ids": top.indices.tolist(), "topk_logits": [[round(x, 3) for x in r] for r in top.values.tolist()]}
    if layer is not None:
        a = cap[site][layer][:, -1]
        res[f"{site}[{layer}]_last_norm"] = [round(float(x), 3) for x in a.norm(dim=-1)]
    return json.dumps(res)


def dispatch(name: str, args: dict, *, arch: dict, weights: dict) -> str:
    if name == "list_tensors":
        return list_tensors(weights, args.get("pattern", "*"))
    if name == "inspect_tensor":
        return inspect_tensor(weights, args["name"])
    if name == "run_forward_probe":
        return run_forward_probe(arch, weights, args["ids"], args.get("layer"), args.get("site", "mlp_in"))
    return json.dumps({"error": f"unknown tool {name}"})
