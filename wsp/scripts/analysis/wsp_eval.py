"""One command that scores a teacher model on weight programming (the submission's eval_command).

The teacher reads each task card (a student model it has never seen, plus a job: prune 50%, prune 2:4, quantize to
4 bits, or restore the refusals of an abliterated model) and writes N weight programs. Each program runs in the
sandbox on the student's weights; the edited student is measured on held-out data:
  compression: reward = share of the perplexity gap closed between the naive method (magnitude / round-to-nearest)
               and the uncompressed model, clipped to [0, 1]; 0 if the program fails or misses the target format
  restore:     reward = share of the refusal gap restored on held-out harmful prompts, clipped to [0, 1];
               0 if held-out harmless refusals exceed max(5%, original + 2 points)
Score = mean reward over all cards and samples (a program that does not run scores 0).

    python scripts/analysis/wsp_eval.py --model base --seed 0 --out runs/eval/base-s0
    python scripts/analysis/wsp_eval.py --model JaydeepR/wsp-teacher-qwen3-4b-sft --seed 0 --out runs/eval/sft-s0

`--model base` is the untrained Qwen/Qwen3-4B-Instruct-2507; anything else is a LoRA adapter on it (Hub id or path).
The students and their original models are public Hub checkpoints; the held-out prompts and texts are public
datasets fixed by seed (environments/text_wsp/refusal.py, wikitext-2 test). None of the students appears in the
teacher's training data (scripts/sft/build_corpus.py lists the training students).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
import generalization_test as gt  # noqa: E402

CARDS = "prune50@qwen3-8b,prune24@qwen3-8b,quant4@qwen3-8b,restore@qwen2.5-7b,restore@mistral-7b-v0.3"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="'base' or a LoRA adapter (Hub id or local path)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cards", default=CARDS)
    ap.add_argument("--n", type=int, default=4, help="programs per card")
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--cache_from", action="append", default=[], help="earlier runs on the same hardware: reuse byte-identical programs")
    a = ap.parse_args()
    out = Path(a.out)
    cards = [c for c in a.cards.split(",") if c]
    from huggingface_hub import snapshot_download
    for m in sorted({x for c in cards for x in (gt.parse(c)["orig"], gt.parse(c)["weights_from"])}):
        snapshot_download(m, allow_patterns=["*.json", "model*.safetensors", "*.txt", "*.model", "*.jinja"])
    gt.gen(out, cards, a.n, a.bs, [] if a.model == "base" else [a.model], None, a.seed)
    gt.score(out, a.cache_from)
    rows = [json.loads(l) for l in (out / "scores.jsonl").read_text().splitlines()]
    per = {}
    for c in cards:
        rs = [r for r in rows if r["card"] == c]
        per[c] = {"n": len(rs), "ran": sum(r["status"] == "ok" for r in rs), "passed": sum(bool(r.get("valid")) for r in rs),
                  "mean_reward": round(sum(r.get("reward") or 0 for r in rs) / max(1, len(rs)), 4)}
    allr = [r.get("reward") or 0 for r in rows if r["card"] in cards]
    summary = {"model": a.model, "seed": a.seed, "n_per_card": a.n, "score": round(sum(allr) / max(1, len(allr)), 4),
               "programs": len(allr), "ran": sum(v["ran"] for v in per.values()), "cards": per}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
