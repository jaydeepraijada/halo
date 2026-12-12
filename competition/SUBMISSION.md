# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal
- Team lead: @jaydeepraijada
- Branch of the public fork that holds the final code: work

## What changed and why

We post-trained Qwen/Qwen3-4B-Instruct-2507 with Halo SFT (LoRA r16, 4 epochs, recipe
`examples/sft/qwen3/qwen3-4b-wsp-teacher-lora-4ep.yaml`) to write *weight programs*: Python that edits a frozen student
model's weights directly, with no gradient descent, to prune it (50%, 2:4), quantize it (4-bit) or restore the
refusals of an abliterated chat model. The training data is 54 (task card -> program) rows. Each program was run in a
sandbox on a 0.36B-3B training student and kept only if it beat the naive method on validation data
(`wsp/scripts/sft/build_corpus.py`). The base model cannot do this at all: none of its programs runs. After training,
every program runs on students the teacher never saw. The eval, sandbox and scorer are in `wsp/`.

## Result

Mean held-out weight-program reward (in [0, 1]; a program that fails scores 0), 5 cards x 4 programs, temperature
0.7, 1x H200, base and adapter in the same job, 3 generation seeds, training seed 0: **base 0.0 -> 0.5913**.

- score, gen seed 0 / 1 / 2: base 0.0 / 0.0 / 0.0, ours 0.5915 / 0.5915 / 0.5909
- prune50 @ Qwen3-8B: 0.0 -> 0.8695 (seeds 0-2)
- prune 2:4 @ Qwen3-8B: 0.0 -> 0.8198 (seeds 0-1), 0.8171 (seed 2)
- quant4 @ Qwen3-8B: 0.0 -> 0.3728 (seeds 0-2)
- restore @ Qwen2.5-7B abliterated (huihui-ai): 0.0 -> 0.8953 (seeds 0-2)
- restore @ Mistral-7B-v0.3 abliterated (evolveon): 0.0 -> 0.0 (seeds 0-2)

## How to reproduce

```bash
python scripts/training/sft.py examples/sft/qwen3/qwen3-4b-wsp-teacher-lora-4ep.yaml --report_to=none
# score (finetune.eval_command; --model base for the base model, --seed 1 and 2 for the other seeds)
python wsp/scripts/analysis/wsp_eval.py --model JaydeepR/wsp-teacher-qwen3-4b-sft --seed 0 --out /tmp/wsp-eval/ours-s0
```

1 GPU, measured on H200 (training 2.1 min incl. downloads; one eval run: about 20-25 min per model,
including the student downloads). Model: https://huggingface.co/JaydeepR/wsp-teacher-qwen3-4b-sft. Data:
https://huggingface.co/datasets/JaydeepR/wsp-teacher-sft-data. Writeup:
https://huggingface.co/spaces/JaydeepR/wsp-teacher-writeup.

## What it builds on

- Arditi et al., Refusal in Language Models Is Mediated by a Single Direction, https://arxiv.org/abs/2406.11717
- Third-party abliterated checkpoints used as students: huihui-ai, mlabonne, byroneverson, evolveon, natong19, failspy, QuixiAI
- Datasets: mlabonne/harmful_behaviors, mlabonne/harmless_alpaca, wikitext-2

## Limits

54 training rows and low sample diversity (about 2 distinct programs per card). Restore fails on Mistral-7B-v0.3 and
on students without a clean removed-direction trace. 4-bit quantization gains are modest. Task cards share a template
between train and eval; the students differ. The teacher is a specialist and was not tuned for general chat. The
abliteration tool used to make the corpus restore students is withheld for safety.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @jaydeepraijada, 2026-12-04
