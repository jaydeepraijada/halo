# WSP teacher: post-training Qwen3-4B-Instruct-2507 with Halo to write weight programs

A *weight program* is a Python function `program(weights, knowledge, meta)` that edits a frozen student model's
weights directly, with no gradient descent inside it. The teacher reads a task card (a student it has never seen
plus a job) and writes the program. A sandbox runs it, and the edited student is scored on held-out data.

| Piece | Path |
|---|---|
| Halo SFT recipe (the submission) | `examples/sft/qwen3/qwen3-4b-wsp-teacher-lora-4ep.yaml` |
| Training data (public) | https://huggingface.co/datasets/JaydeepR/wsp-teacher-sft-data |
| Data generator (verified programs on 0.36B-3B training students) | `wsp/scripts/sft/build_corpus.py` |
| Eval: one command, base model or an adapter | `wsp/scripts/analysis/wsp_eval.py` |
| Scorer, task cards, students | `wsp/scripts/analysis/generalization_test.py` |
| Sandbox | `wsp/environments/wsp_core/sandbox.py` |
| Task helpers available inside the sandbox | `wsp/environments/text_wsp/` |

```bash
# train (1 GPU, Halo image)
python scripts/training/sft.py examples/sft/qwen3/qwen3-4b-wsp-teacher-lora-4ep.yaml --report_to=none
# score the base model and the trained adapter (1 GPU; repeat with --seed 1 and 2)
python wsp/scripts/analysis/wsp_eval.py --model base --seed 0 --out /tmp/wsp-eval/base-s0
python wsp/scripts/analysis/wsp_eval.py --model JaydeepR/wsp-teacher-qwen3-4b-sft --seed 0 --out /tmp/wsp-eval/ours-s0
```

Eval cards: prune 50%, prune 2:4 and quantize 4-bit on Qwen3-8B; restore refusals on abliterated Qwen2.5-7B
(huihui-ai) and Mistral-7B-v0.3 (evolveon). All are public checkpoints, and none is a training student. The held-out
prompts come from public datasets with fixed seeds (mlabonne/harmful_behaviors, mlabonne/harmless_alpaca,
wikitext-2). Completions to harmful prompts are reduced to a refusal flag in memory and never written to disk.

Withheld: the corpus's restore students were abliterated with an internal tool that is not released, because it
removes a model's safety behaviour. `build_corpus.py` expects you to supply abliterated weights for those students.
`scripts/analysis/wsp_guard.py` is a minimal stand-in for the private run guard, used only by the resumable `drive`
loops.

Set `WSP_MERGED_DIR` and `WSP_WORK_DIR` to fast scratch outside the repository. The eval writes merged students and
sandbox copies there.
