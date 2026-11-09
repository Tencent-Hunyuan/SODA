# SODA

SODA trains a video captioning model using unlabeled videos. It checks a draft caption against the video and audio, revises it, and uses the revised caption to train the model.

![SODA: caption revision with two question streams, followed by teacher–student distillation.](assets/framework.png)

**Phase A — Check and revise.** One question stream checks details in the draft. The other looks for missing details in the video. The teacher answers each question five times, keeps consistent answers, and revises the caption.

**Phase B — Train.** The student learns from a frozen teacher that receives the draft and accepted answers. The process runs for two rounds.

## Installation

Use Python 3.10+ in a CUDA environment.

```bash
pip install -e ./ms-swift
pip install -r requirements.txt
pip install flash-attn --no-build-isolation
```

The repository includes the ms-swift changes used for training. See [dependencies](requirements.txt) and [framework notes](docs/bundled_framework.md).

## Model weights

The paper's Frozen Teacher, Round 2 model is stored locally in `ckpts/`:

```text
ckpts/
├── config.json
├── tokenizer.json
├── model.safetensors.index.json
├── model-00001-of-00005.safetensors
├── ...
└── model-00005-of-00005.safetensors
```

Weights will be released separately on Hugging Face. The whole `ckpts/` directory is Git-ignored. File hashes are listed in the [model manifest](docs/paper_model_manifest.json).

## Training

Prepare the videos listed in `data/train.jsonl`, then pass the **base Qwen2.5-Omni-7B model** to the training script:

```bash
bash scripts/train.sh \
  --model /path/to/Qwen2.5-Omni-7B \
  --jsonl data/train.jsonl
```

The default recipe uses 8 GPUs, two rounds, vLLM for Phase A, and LoRA for Phase B. Each Phase A stage has a 4096-token output limit. The five QA passes use independent seeds.

For a small trial run, add `--debug --rounds 1`.

[Data preparation](data/README.md) · [Training and resume](docs/training.md) · [All settings](docs/default_recipe.md)

## Evaluation

Prepare the five benchmarks using the [data guide](data/README.md). To run inference with the paper model:

```bash
bash scripts/eval.sh --model ./ckpts --skip-score
```

This writes predictions to `outputs/eval/ckpts/`. Use `--only omni_cloze` to run one benchmark, or a comma-separated list to select several.

Omni-Cloze, VCapsBench-Omni and UGC-VideoCap use a text judge. Put the endpoint, model and output paths in an external config, then run:

```bash
bash scripts/score.sh --config /path/to/judge.json
```

VideoHallucer and Video-MME v2 score the model's answers directly:

```bash
python -m soda.eval.score_videohallucer \
  --input outputs/eval/ckpts/videohallucer_output.jsonl \
  --output outputs/eval/ckpts/videohallucer_scores.json

python -m soda.eval.score_videomme_v2 \
  --input outputs/eval/ckpts/videomme_v2_output.jsonl \
  --output outputs/eval/ckpts/videomme_v2_scores.json
```

See the [evaluation guide](docs/evaluation.md) for judge configuration, saved replies and retries.

## Saved paper evaluations

The [evaluation records](eval/records/paper_frozen_teacher_round2/README.md) contain model answers, saved judge replies and gold answers. Recompute the available scores without calling an API:

```bash
python eval/recompute_paper_records.py
```

The record index lists the sample counts, corresponding paper columns and missing records. For Omni-Cloze, the paper numbers use `score = (correct - wrong) / total`; `accuracy` is reported separately.

[Scoring rules](docs/evaluation_rules.md) · [Judge prompts](docs/evaluation_prompts.md)

SODA is released under [Apache 2.0](LICENSE). The bundled framework has its own [license](ms-swift/LICENSE).
