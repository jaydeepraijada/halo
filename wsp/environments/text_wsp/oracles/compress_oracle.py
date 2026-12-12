"""Oracle weight program for Track B: prune or quantize a student, gradient-free (Tier B).

knowledge:
  calib_ids : public calibration token sequences (equal length)
  target    : {"kind": "prune", "method": "magnitude"|"wanda"|"sparsegpt", "sparsity": 0.5, "n": 0, "m": 0}
              {"kind": "quant", "method": "rtn"|"gptq", "bits": 4, "group": 128}
Every Linear inside the decoder blocks is processed; embeddings/norms untouched; shapes and dtypes
preserved (quantization is simulated in the original dtype).
"""
import torch

import compress_ops as co
from wsp_student import Student


def program(weights, knowledge, meta):
    cfg = meta["arch"]
    t = knowledge["target"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    needs_h = t["method"] in ("wanda", "sparsegpt", "gptq")
    H = co.layer_hessians(Student(cfg, weights, device=dev, dtype=torch.bfloat16 if dev == "cuda" else torch.float32),
                         knowledge["calib_ids"]) if needs_h else {}
    for l, name, src in co.linear_names(cfg["num_hidden_layers"]):
        W = weights[name]
        Wf = W.to(dev).float()
        h = H.get((l, src))
        if t["kind"] == "prune":
            sp, n, m = t.get("sparsity", 0.5), t.get("n", 0), t.get("m", 0)
            if t["method"] == "magnitude":
                Wn = co.prune_magnitude(Wf, sp, n, m)
            elif t["method"] == "wanda":
                Wn = co.prune_wanda(Wf, h, sp, n, m)
            else:
                Wn = co.prune_sparsegpt(Wf, h, sp, n, m)
        else:
            Wn = co.quant_rtn(Wf, t["bits"], t["group"]) if t["method"] == "rtn" else co.quant_gptq(Wf, h, t["bits"], t["group"])
        weights[name] = Wn.to(W.dtype).cpu()
    return weights
