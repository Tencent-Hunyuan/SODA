<h1 align="center">
  <a href="https://aclanthology.org/2026.emnlp-main.651/">[EMNLP26 Highlight] Self-Supervised On-Policy Distillation for Omni-Modal Video Captioning</a>
</h1>

<p align="center">
  <strong>Zinuo Li<sup>1</sup>, Yongxin Guo<sup>2</sup>, Xin Li<sup>3</sup>, Hao Tan<sup>3</sup>, Zhao Zhong<sup>3</sup>,<br>
  Liefeng Bo<sup>3</sup>, Mohammed Bennamoun<sup>1</sup>, Farid Boussaid<sup>1</sup>, Qiuhong Ke<sup>4</sup></strong>
</p>

<p align="center">
  <strong><sup>1</sup> University of Western Australia &nbsp; <sup>2</sup> Chinese University of Hong Kong (SZ)<br>
  <sup>3</sup> Tencent Hunyuan &nbsp; <sup>4</sup> Monash University</strong>
</p>

<p align="center"><strong>🏆 EMNLP 2026 SAC Highlight Award</strong></p>

<p align="center">
  <img alt="arXiv: Coming soon" src="https://img.shields.io/badge/arXiv-Coming%20soon-b31b1b?logo=arxiv&amp;logoColor=white">
</p>

SODA trains a video captioning model using unlabeled videos. It checks a draft caption against the video and audio, revises it, and uses the revised caption to train the model.

<p align="left">
  <img src="assets/framework.png" alt="SODA framework" width="100%">
</p>

**Phase A — Check and revise.** One question stream checks details in the draft. The other looks for missing details in the video. The teacher answers each question five times, keeps consistent answers, and revises the caption.

**Phase B — Train.** The student learns from a frozen teacher that receives the draft and accepted answers. The process runs for two rounds.

## Installation

Use Python 3.10+ in a CUDA environment.

```bash
pip install -e ./ms-swift
pip install -r requirements.txt
pip install flash-attn --no-build-isolation
```

The repository includes the ms-swift changes used for training. See [dependencies](requirements.txt).

## Training

Prepare the videos listed in `data/train.jsonl`, then pass the **base Qwen2.5-Omni-7B model** to the training script:

```bash
bash scripts/train.sh \
  --model /path/to/Qwen2.5-Omni-7B \
  --jsonl data/train.jsonl
```

The default recipe uses 8 GPUs, two rounds, vLLM for Phase A, and LoRA for Phase B. Each Phase A stage has a 4096-token output limit. The five QA passes use independent seeds.

For a small trial run, add `--debug --rounds 1`.

[Data preparation](data/README.md) · Run <code>bash scripts/train.sh --help</code> for training options.

## Evaluation

Prepare the five benchmarks using the [data guide](data/README.md). To run inference with a local model:

```bash
MODEL=/path/to/model
EVAL_DIR="outputs/eval/$(basename "$MODEL")"
bash scripts/eval.sh --model "$MODEL" --skip-score
```

Predictions are saved in `$EVAL_DIR`. Use `--only omni_cloze` to run one benchmark, or a comma-separated list to select several.

Omni-Cloze, VCapsBench-Omni and UGC-VideoCap use a text judge. Put the endpoint, model and output paths in an external config, then run:

```bash
bash scripts/score.sh --config /path/to/judge.json
```

VideoHallucer and Video-MME v2 score the model's answers directly:

```bash
python -m soda.eval.score_videohallucer \
  --input "$EVAL_DIR/videohallucer_output.jsonl" \
  --output "$EVAL_DIR/videohallucer_scores.json"

python -m soda.eval.score_videomme_v2 \
  --input "$EVAL_DIR/videomme_v2_output.jsonl" \
  --output "$EVAL_DIR/videomme_v2_scores.json"
```

## Saved paper evaluations

The [evaluation records](eval/records/paper_frozen_teacher_round2/README.md) contain model answers, saved judge replies and gold answers. Recompute the available scores without calling an API:

```bash
python eval/recompute_paper_records.py
```

The record index lists the sample counts, corresponding paper columns and missing records. For Omni-Cloze, the paper numbers use `score = (correct - wrong) / total`; `accuracy` is reported separately.

SODA is released under [Apache 2.0](LICENSE). The bundled framework has its own [license](ms-swift/LICENSE).
