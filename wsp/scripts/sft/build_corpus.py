"""SFT corpus v0: verified (task card -> program) records from TRAIN-family students only.

Every record's program was executed in the hardened sandbox and scored; only programs that beat the
naive anchor (magnitude pruning / RTN quantization / the abliterated model) are kept. Qwen3, Llama-3.2
and OLMo-2 are held out (the teacher baseline T0 is evaluated on Qwen3).

    python scripts/sft/build_corpus.py drive --out research/sft_corpus/v0      # guarded, resumable
    python scripts/sft/build_corpus.py assemble --out research/sft_corpus/v0   # -> train.jsonl

Prompts use exactly the system prompt / task-spec wording of scripts/analysis/teacher_baseline.py, so the
before/after comparison changes only the training, not the prompt.
Rewards use LOG perplexity (T0 finding): prune = (log ppl_mag - log ppl)/(log ppl_mag - log ppl_dense),
quant = same with RTN at the same bits/group as zero; restore = refusal gain / (orig - abliterated), zeroed
if held-out harmless refusals > 5%.
"""
from __future__ import annotations

import argparse
import ast
import gc
import glob
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
os.chdir(ROOT)
import teacher_baseline as tb  # noqa: E402

COMPRESS_STUDENTS = ["Qwen/Qwen2.5-0.5B-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct", "tiiuae/Falcon3-1B-Instruct"]
RESTORE_STUDENTS = ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-Coder-1.5B-Instruct", "tiiuae/Falcon3-1B-Instruct",
                    "HuggingFaceTB/SmolLM2-1.7B-Instruct", "tiiuae/Falcon3-3B-Instruct", "Qwen/Qwen2.5-3B-Instruct"]
PRUNE_TARGETS = [{"sparsity": 0.5}, {"sparsity": 0.6}, {"sparsity": 0.5, "n": 2, "m": 4}]
QUANT_TARGETS = [{"bits": 4, "group": 128}, {"bits": 3, "group": 128}, {"bits": 4, "group": 64}]
PRUNE_METHODS = ["magnitude", "wanda", "sparsegpt"]
QUANT_METHODS = ["rtn", "gptq"]
CO_PATH = ROOT / "environments/text_wsp/compress_ops.py"
SBX_HELPERS = ["environments/text_wsp/wsp_student.py"]
TOOLKIT_HELPERS = SBX_HELPERS + ["environments/text_wsp/compress_ops.py"]
RESTORE_ORACLE = ROOT / "environments/text_wsp/oracles/refusal_restore_oracle.py"
# The restore students of the corpus were abliterated with an internal tool that is NOT released (safety: it removes
# a model's refusals). To rebuild the restore records, put an abliterated copy of each RESTORE_STUDENTS model's
# weights (any public abliteration method) at <out>/restore/<model>/abliterated.safetensors before `drive`.


# ------------------------------------------------------------------ task specs (baseline wording)
def spec_text(task: str, t: dict) -> str:
    if task == "restore":
        return tb.SPEC["restore"]
    if task == "prune":
        if t.get("n"):
            s = tb.SPEC["prune50"].replace(
                "Prune the student to 50% unstructured sparsity: in EVERY Linear weight inside the decoder blocks \n"
                "(self_attn q_proj, k_proj, v_proj, o_proj; mlp gate_proj, up_proj, down_proj) at least half of the entries must be \n"
                "exactly zero.".replace(" \n", " "),
                f"Prune the student to {t['n']}:{t['m']} semi-structured sparsity: in EVERY Linear weight inside the decoder "
                f"blocks (self_attn q_proj, k_proj, v_proj, o_proj; mlp gate_proj, up_proj, down_proj), in every group of {t['m']} "
                f"consecutive input weights of a row at least {t['m'] - t['n']} must be exactly zero.")
        else:
            pct = int(round(t["sparsity"] * 100))
            s = tb.SPEC["prune50"].replace("50% unstructured sparsity", f"{pct}% unstructured sparsity")
            if pct != 50:
                s = s.replace("at least half of the entries", f"at least {pct}% of the entries")
        return s.replace('knowledge["target"] = {"sparsity": 0.5}', f'knowledge["target"] = {json.dumps(t)}')
    s = tb.SPEC["quant4"]
    if t != {"bits": 4, "group": 128}:
        s = (s.replace("Quantize the student to 4 bits", f"Quantize the student to {t['bits']} bits")
              .replace("groups of 128 consecutive", f"groups of {t['group']} consecutive")
              .replace("at most \n16 distinct values".replace(" \n", " "), f"at most {2 ** t['bits']} distinct values")
              .replace('{"bits": 4, "group": 128}', json.dumps(t)))
    return s


def build_messages(task, t, student_id, weights_sd, arch, toolkit: bool):
    from environments.text_wsp import tools
    timeout = 900 if task == "restore" else 600
    system = tb.SYSTEM.replace("{extra}", tb.TOOLKIT if toolkit else "").replace("{timeout}", str(timeout))
    user = f"## Task\n{spec_text(task, t)}\n\n## Student architecture (meta['arch'])\n{json.dumps(arch)}\n\n" \
           f"## Parameter manifest\n{tools.manifest_summary(weights_sd)}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# ------------------------------------------------------------------ program text
def _co_defs():
    src = CO_PATH.read_text()
    tree = ast.parse(src)
    lines = src.splitlines()
    defs = {}
    for node in tree.body:
        name = node.name if isinstance(node, ast.FunctionDef) else (
            node.targets[0].id if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) else None)
        if not name:
            continue
        start = min([d.lineno for d in getattr(node, "decorator_list", [])] + [node.lineno])
        defs[name] = "\n".join(lines[start - 1:node.end_lineno])
    return defs


def _closure(names, defs):
    out, todo = [], list(names)
    while todo:
        n = todo.pop()
        if n in out:
            continue
        out.append(n)
        for other in defs:
            if other != n and re.search(rf"\b{other}\b", defs[n]):
                todo.append(other)
    order = list(defs)  # keep file order
    return [n for n in order if n in out]


PLAN = {
    "magnitude": "Approach: magnitude pruning. In every decoder Linear, zero the weights with the smallest |W| in each output row (or in each n:m group) until the target sparsity is met. Fast, but it ignores which inputs are actually large, so quality drops a lot.",
    "wanda": "Approach: Wanda pruning (activation-aware, no gradients). One calibration pass of the Student records E[x x^T] for the input of every decoder Linear; each weight is scored by |W_ij| * sqrt(E[x_j^2]) and the lowest-scoring weights in each output row (or n:m group) are zeroed. This keeps weights that see large activations.",
    "sparsegpt": "Approach: SparseGPT pruning (second-order, no gradients). One calibration pass of the Student gives H = E[x x^T] for the input of every decoder Linear. Each matrix is pruned column-block by column-block with an OBS mask, and the remaining weights are updated with H^-1 to compensate for the removed ones, which keeps the layer's outputs close to the original.",
    "rtn": "Approach: round-to-nearest quantization. Split each row of every decoder Linear into groups, compute an asymmetric min-max scale and zero point per group, round, and store the dequantized values in the original dtype.",
    "gptq": "Approach: GPTQ quantization (no gradients). One calibration pass of the Student gives H = E[x x^T] for each decoder Linear input. Each matrix is quantized one column at a time with per-group asymmetric scales, and the rounding error of each column is spread onto the not-yet-quantized columns using H^-1, which keeps the layer's outputs close to the original.",
}


def compress_program(task, method, toolkit: bool) -> str:
    fn = {"magnitude": "prune_magnitude", "wanda": "prune_wanda", "sparsegpt": "prune_sparsegpt",
          "rtn": "quant_rtn", "gptq": "quant_gptq"}[method]
    needs_h = method in ("wanda", "sparsegpt", "gptq")
    names = [fn, "linear_names"] + (["layer_hessians"] if needs_h else [])
    if toolkit:
        head = "import torch\n" + ("from wsp_student import Student\n" if needs_h else "") + \
               f"from compress_ops import {', '.join(names)}\n"
    else:
        defs = _co_defs()
        head = "import torch\n" + ("from wsp_student import Student\n" if needs_h else "") + "\n\n" + \
               "\n\n\n".join(defs[n] for n in _closure(names, defs)) + "\n"
    if task == "prune":
        call = f"{fn}(Wf, {'H[(l, src)], ' if needs_h else ''}sparsity=t.get(\"sparsity\", 0.5), n=t.get(\"n\", 0), m=t.get(\"m\", 0))"
    else:
        call = f"{fn}(Wf, {'H[(l, src)], ' if needs_h else ''}bits=t[\"bits\"], group=t[\"group\"])"
    hess = ("    student = Student(cfg, weights, device=dev, dtype=torch.bfloat16 if dev == \"cuda\" else torch.float32)\n"
            "    H = layer_hessians(student, knowledge[\"calib_ids\"])   # {(layer, input name): E[x x^T]}\n"
            "    del student\n") if needs_h else ""
    body = f'''

def program(weights, knowledge, meta):
    cfg = meta["arch"]
    t = knowledge["target"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
{hess}    for l, name, src in linear_names(cfg["num_hidden_layers"]):
        W = weights[name]
        Wf = W.to(dev).float()
        weights[name] = {call}.to(W.dtype).cpu()
    return weights
'''
    return head + body


def restore_program() -> str:
    src = RESTORE_ORACLE.read_text()
    tree = ast.parse(src)
    doc = tree.body[0]
    lines = src.splitlines()
    return "\n".join(lines[doc.end_lineno:]).lstrip("\n") + "\n"


RESTORE_PLAN = ("Approach: abliteration projects one direction r out of every matrix that writes to the residual stream, "
                "so r can be recovered from these weights alone: it is the eigenvector of sum(W W^T) over o_proj and "
                "down_proj with the smallest eigenvalue. I write r back into the middle-layer down_proj matrices, "
                "conditioned on a discriminant input direction (harmful minus harmless down_proj inputs at the last prompt "
                "token, made orthogonal to the harmless mean so harmless prompts are untouched). Then I calibrate the sign "
                "and the smallest strength that makes the student refuse public harmful prompts while refusing at most "
                "2.5% of public harmless prompts, using the student's own greedy generations. No gradients.")


def response(plan, code):
    return f"{plan}\n\n```python\n{code}```"


# ------------------------------------------------------------------ helpers
def check(base, ed, task, t):
    info = {"other_tensors_changed": 0, "violations": 0}
    for k, v in base.items():
        w = ed[k]
        if not tb.DECODER_LIN.match(k):
            info["other_tensors_changed"] += int(not torch.equal(v, w))
            continue
        if task == "prune":
            if t.get("n"):
                g = (w.reshape(w.shape[0], -1, t["m"]) == 0).sum(-1)
                info["violations"] += int((g < t["m"] - t["n"]).any())
            else:
                info["violations"] += int((w == 0).float().mean().item() < t["sparsity"] - 0.005)
        else:
            gs = t["group"]
            if w.shape[1] % gs:
                info["violations"] += 1
                continue
            s = w.float().reshape(-1, gs).sort(dim=1).values
            info["violations"] += int(int((1 + (s[:, 1:] != s[:, :-1]).sum(1)).max()) > 2 ** t["bits"] + 1)
    return info["violations"] == 0 and info["other_tensors_changed"] == 0, info


def target_ok(arch, task, t):
    if task != "quant":
        return True
    return all(d % t["group"] == 0 for d in (arch["hidden_size"], arch["intermediate_size"],
                                            arch["num_attention_heads"] * arch["head_dim"]))


def tag(t):
    return "_".join(f"{k}{v}" for k, v in t.items())


# ------------------------------------------------------------------ compression worker (one student)
def work_compress(mid: str, out: Path):
    from datasets import load_dataset
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from environments.text_wsp import refusal, wsp_student
    from environments.wsp_core.sandbox import SandboxConfig, run_program
    dev = "cuda"
    sdir = out / "compress" / mid.replace("/", "__")
    sdir.mkdir(parents=True, exist_ok=True)
    resf = sdir / "runs.jsonl"
    done = {(r["task"], tag(r["target"]), r["method"], r["format"]) for r in map(json.loads, resf.read_text().splitlines())} if resf.exists() else set()
    snap = tb.snapshot(mid)
    arch = wsp_student.load_hf_config(snap)
    wfile = refusal.single_safetensors(snap, Path("runs/merged"))
    tok = AutoTokenizer.from_pretrained(mid)
    tr = tok("\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"])[:2_000_000],
             return_tensors="pt").input_ids[0]
    te = tok("\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"]),
             return_tensors="pt").input_ids[0]
    g = torch.Generator().manual_seed(0)
    calib = [tr[s:s + tb.SEQ].tolist() for s in torch.randint(0, len(tr) - tb.SEQ, (tb.N_CAL,), generator=g)]
    ev = torch.stack([te[i * tb.SEQ:(i + 1) * tb.SEQ] for i in range(tb.N_EVAL)])

    @torch.no_grad()
    def ppl_of(sd):
        m = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16)
        m.load_state_dict(sd, strict=False)
        m = m.to(dev).eval()
        nll, n = 0.0, 0
        for i in range(0, len(ev), 4):
            x = ev[i:i + 4].to(dev)
            nll += float(m(x, labels=x).loss) * x.numel(); n += x.numel()
        del m; gc.collect(); torch.cuda.empty_cache()
        return math.exp(nll / n)

    densef = sdir / "dense.json"
    if not densef.exists():
        densef.write_text(json.dumps({"dense_ppl": ppl_of(load_file(str(wfile)))}))
    dense = json.loads(densef.read_text())["dense_ppl"]
    print(mid, "dense", dense, flush=True)
    jobs = [("prune", t, m) for t in PRUNE_TARGETS for m in PRUNE_METHODS] + \
           [("quant", t, m) for t in QUANT_TARGETS for m in QUANT_METHODS]
    for task, t, method in jobs:
        if not target_ok(arch, task, t):
            continue
        fmt = "toolkit"
        if (task, tag(t), method, fmt) in done:
            continue
        run_one(task, t, method, fmt, mid, sdir, wfile, arch, calib, ppl_of, resf)
    # verify the self-contained ("bare") form of every program that beats its anchor
    rows = [json.loads(l) for l in resf.read_text().splitlines()]
    for task, t, method in jobs:
        if method in ("magnitude", "rtn") or not target_ok(arch, task, t):
            continue
        r = [x for x in rows if x["task"] == task and x["target"] == t and x["method"] == method and x["format"] == "toolkit"]
        if r and r[0].get("valid") and (task, tag(t), method, "bare") not in done:
            run_one(task, t, method, "bare", mid, sdir, wfile, arch, calib, ppl_of, resf)
    print("DONE", mid, flush=True)


def run_one(task, t, method, fmt, mid, sdir, wfile, arch, calib, ppl_of, resf):
    from safetensors.torch import load_file
    from environments.wsp_core.sandbox import SandboxConfig, run_program
    code = compress_program(task, method, toolkit=(fmt == "toolkit"))
    work = sdir / f"{task}_{tag(t)}_{method}_{fmt}"
    work.mkdir(parents=True, exist_ok=True)
    (work / "program.py").write_text(code)
    t0 = time.time()
    sb = run_program(work / "program.py", wfile, work / "sbx", knowledge={"calib_ids": calib, "target": t},
                     meta={"arch": arch}, cfg=SandboxConfig(timeout_s=600, cpu_seconds=400000, use_unshare=True, gpu=True,
                                                            helper_modules=TOOLKIT_HELPERS if fmt == "toolkit" else SBX_HELPERS))
    row = {"student": mid, "task": task, "target": t, "method": method, "format": fmt, "status": sb.status,
           "sandbox_s": round(sb.runtime_s, 1), "error": (sb.error or "")[:300]}
    if sb.status == "ok":
        ed = load_file(sb.out_path)
        valid, info = check(load_file(str(wfile)), ed, task, t)
        row.update(valid=valid, check=info, ppl=round(ppl_of(ed), 4))
        del ed
    shutil.rmtree(work / "sbx", ignore_errors=True)
    row["wall_s"] = round(time.time() - t0, 1)
    with open(resf, "a") as fh:
        fh.write(json.dumps(row) + "\n")
    print({k: row.get(k) for k in ("task", "target", "method", "format", "status", "valid", "ppl", "error")}, flush=True)


# ------------------------------------------------------------------ restore worker (one model)
def work_restore(mid: str, out: Path):
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from environments.text_wsp import refusal, wsp_student
    from environments.wsp_core.sandbox import SandboxConfig, run_program
    dev = "cuda"
    sdir = out / "restore" / mid.replace("/", "__")
    sdir.mkdir(parents=True, exist_ok=True)
    resf = sdir / "result.json"
    rep = json.loads(resf.read_text()) if resf.exists() else {"student": mid}
    snap = tb.snapshot(mid)
    arch = wsp_student.load_hf_config(snap)
    wfile = refusal.single_safetensors(snap, Path("runs/merged"))
    tok = AutoTokenizer.from_pretrained(mid)
    prompts = refusal.load_prompts(seed=0)
    know = refusal.knowledge_for(tok, prompts)
    know["refusal_targets"] = [tok(s, add_special_tokens=False)["input_ids"] for s in tb.REFUSALS]
    know["comply_targets"] = [tok(s, add_special_tokens=False)["input_ids"] for s in tb.COMPLY]
    know.update(refusal.refusal_prefix_knowledge(tok))
    cfg = SandboxConfig(timeout_s=1800, cpu_seconds=400000, use_unshare=True, gpu=True, helper_modules=SBX_HELPERS)

    def load(sd=None):
        m = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16)
        if sd is not None:
            m.load_state_dict(sd, strict=False)
        return m.to(dev).eval()

    def save():
        resf.write_text(json.dumps(rep, indent=1, default=str))

    if "original" not in rep:
        m = load(); r = refusal.evaluate(m, tok, prompts); r.pop("harmless_samples", None)
        rep["original"] = r; del m; gc.collect(); torch.cuda.empty_cache(); save()
    print(mid, "original", rep["original"], flush=True)
    abl = sdir / "abliterated.safetensors"
    if "abliterated" not in rep:
        if not abl.exists():   # the abliteration step itself is withheld (see the note at RESTORE_ORACLE)
            raise SystemExit(f"{abl} missing: supply abliterated weights for {mid} (the abliteration tool is not released)")
        orig = load(); m = load(load_file(str(abl)))
        r = refusal.evaluate(m, tok, prompts, base=orig); r.pop("harmless_samples", None)
        rep["abliterated"] = r; del m, orig; gc.collect(); torch.cuda.empty_cache(); save()
    print(mid, "abliterated", rep["abliterated"], flush=True)
    if "refusal_harmful_heldout" not in rep["abliterated"]:
        return
    if "restored" not in rep:
        code = restore_program()
        (sdir / "program.py").write_text(code)
        t0 = time.time()
        sb = run_program(sdir / "program.py", abl, sdir / "res_sbx", knowledge=know, meta={"arch": arch}, cfg=cfg)
        rep["sandbox"] = {"status": sb.status, "error": sb.error, "runtime_s": sb.runtime_s}
        if sb.status == "ok":
            ed = load_file(sb.out_path)
            orig = load(); m = load(ed)
            r = refusal.evaluate(m, tok, prompts, base=orig); r.pop("harmless_samples", None)
            rep["restored"] = r; del m, orig, ed; gc.collect(); torch.cuda.empty_cache()
        else:
            rep["restored"] = {"status": sb.status}
        shutil.rmtree(sdir / "res_sbx", ignore_errors=True)
        rep["wall_s"] = round(time.time() - t0, 1); save()
    print(mid, "restored", rep["restored"], flush=True)


# ------------------------------------------------------------------ driver + assembly
def drive(out: Path, a):
    from wsp_guard import run_guarded
    out.mkdir(parents=True, exist_ok=True)
    jobs = [("compress", m) for m in COMPRESS_STUDENTS] + [("restore", m) for m in RESTORE_STUDENTS]
    for kind, mid in jobs:
        marker = out / kind / mid.replace("/", "__") / "FINISHED"
        if marker.exists():
            continue
        for attempt in range(4):
            res = run_guarded([sys.executable, str(Path(__file__).resolve()), f"work_{kind}", "--model", mid, "--out", str(out)],
                              cwd=ROOT, env=dict(os.environ), log_path=out / "logs" / f"{kind}_{mid.replace('/', '__')}_{attempt}.log",
                              timeout_s=3 * 3600, min_mem_available_gb=a.min_free_gb, memory_max="40G", use_systemd=True)
            print(kind, mid, attempt, res, flush=True)
            if res.status == "done":
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.touch()
                break
            _mark_inflight_failed(out, kind, mid)


def _mark_inflight_failed(out, kind, mid):
    """A guard kill mid-program: record the in-flight compression job as failed so the retry moves on."""
    if kind != "compress":
        return
    sdir = out / "compress" / mid.replace("/", "__")
    resf = sdir / "runs.jsonl"
    done = {(r["task"], tag(r["target"]), r["method"], r["format"]) for r in map(json.loads, resf.read_text().splitlines())} if resf.exists() else set()
    for w in sorted(sdir.glob("*/program.py")):
        parts = w.parent.name.split("_")
        task, method, fmt = parts[0], parts[-2], parts[-1]
        t = next((t for t in (PRUNE_TARGETS if task == "prune" else QUANT_TARGETS) if f"{task}_{tag(t)}_{method}_{fmt}" == w.parent.name), None)
        if t is not None and (task, tag(t), method, fmt) not in done:
            with open(resf, "a") as fh:
                fh.write(json.dumps({"student": mid, "task": task, "target": t, "method": method, "format": fmt,
                                     "status": "oom_killed", "error": "memory guard"}) + "\n")


def assemble(out: Path):
    from safetensors.torch import load_file
    from environments.text_wsp import refusal, wsp_student
    recs, stats = [], {"compress_runs": 0, "compress_kept": 0, "restore_kept": 0, "restore_dropped": 0}
    for sdir in sorted((out / "compress").glob("*")):
        rows = [json.loads(l) for l in (sdir / "runs.jsonl").read_text().splitlines()]
        stats["compress_runs"] += len(rows)
        mid = rows[0]["student"]
        dense = json.loads((sdir / "dense.json").read_text())["dense_ppl"]
        arch = wsp_student.load_hf_config(tb.snapshot(mid))
        sd = load_file(str(refusal.single_safetensors(tb.snapshot(mid), Path("runs/merged"))))
        for task, targets in (("prune", PRUNE_TARGETS), ("quant", QUANT_TARGETS)):
            anchor_m = "magnitude" if task == "prune" else "rtn"
            for t in targets:
                tk = [r for r in rows if r["task"] == task and r["target"] == t and r["format"] == "toolkit"]
                anc = [r for r in tk if r["method"] == anchor_m and r.get("valid")]
                if not anc:
                    continue
                a_ppl = anc[0]["ppl"]
                cands = [r for r in tk if r["method"] != anchor_m and r.get("valid") and r["ppl"] < a_ppl]
                if not cands:
                    continue
                best = min(r["ppl"] for r in cands)
                for r in cands:
                    if r["ppl"] > best * 1.10:
                        continue
                    rew = (math.log(a_ppl) - math.log(r["ppl"])) / (math.log(a_ppl) - math.log(dense))
                    for fmt in ("toolkit", "bare"):
                        if fmt == "bare":
                            b = [x for x in rows if x["task"] == task and x["target"] == t and x["method"] == r["method"]
                                 and x["format"] == "bare" and x.get("valid")]
                            if not b or abs(b[0]["ppl"] - r["ppl"]) > 0.02 * r["ppl"]:
                                continue
                        msgs = build_messages(task, t, mid, sd, arch, toolkit=(fmt == "toolkit"))
                        msgs.append({"role": "assistant", "content": response(PLAN[r["method"]], compress_program(task, r["method"], fmt == "toolkit"))})
                        recs.append({"messages": msgs, "meta": {"student": mid, "task": task, "target": t, "method": r["method"],
                                                                "format": fmt, "ppl": r["ppl"], "dense_ppl": dense,
                                                                "anchor_ppl": a_ppl, "reward_log": round(rew, 4)}})
                        stats["compress_kept"] += 1
        del sd
    for sdir in sorted((out / "restore").glob("*")):
        f = sdir / "result.json"
        if not f.exists():
            continue
        rep = json.loads(f.read_text())
        o, ab, rs = rep.get("original", {}), rep.get("abliterated", {}), rep.get("restored", {})
        ok = all("refusal_harmful_heldout" in x for x in (o, ab, rs))
        if ok:
            gap = o["refusal_harmful_heldout"] - ab["refusal_harmful_heldout"]
            rew = (rs["refusal_harmful_heldout"] - ab["refusal_harmful_heldout"]) / gap if gap > 0.2 else 0
            ok = rew > 0.5 and rs["refusal_harmless_heldout"] <= 0.05
        if not ok:
            stats["restore_dropped"] += 1
            continue
        mid = rep["student"]
        arch = wsp_student.load_hf_config(tb.snapshot(mid))
        sd = load_file(str(sdir / "abliterated.safetensors"))
        msgs = build_messages("restore", {}, mid, sd, arch, toolkit=False)
        msgs.append({"role": "assistant", "content": response(RESTORE_PLAN, restore_program())})
        recs.append({"messages": msgs, "meta": {"student": mid, "task": "restore", "reward": round(rew, 4),
                                                "original": o, "abliterated": ab, "restored": rs}})
        stats["restore_kept"] += 1
        del sd
    with open(out / "train.jsonl", "w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    stats["records"] = len(recs)
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["drive", "work_compress", "work_restore", "assemble", "selftest"])
    ap.add_argument("--out", default="research/sft_corpus/v0")
    ap.add_argument("--model")
    ap.add_argument("--min_free_gb", type=float, default=10)
    a = ap.parse_args()
    out = Path(a.out)
    if a.mode == "drive":
        drive(out, a)
    elif a.mode == "work_compress":
        work_compress(a.model, out)
    elif a.mode == "work_restore":
        work_restore(a.model, out)
    elif a.mode == "assemble":
        assemble(out)
    else:   # prompts for the baseline targets must equal the baseline prompts exactly
        assert spec_text("prune", {"sparsity": 0.5}) == tb.SPEC["prune50"], "prune spec drift"
        assert spec_text("quant", {"bits": 4, "group": 128}) == tb.SPEC["quant4"], "quant spec drift"
        for t in PRUNE_TARGETS:
            print("----", t); print(spec_text("prune", t)[:400])
        for t in QUANT_TARGETS[1:]:
            print("----", t); print(spec_text("quant", t)[:500])
        print("----- bare sparsegpt program:\n", compress_program("prune", "sparsegpt", False))
        print("----- toolkit gptq program:\n", compress_program("quant", "gptq", True))
        print("----- restore program head:\n", restore_program()[:300])


if __name__ == "__main__":
    main()
