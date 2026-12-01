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
  <a href="https://arxiv.org/abs/2611.36990"><img alt="arXiv: 2611.36990" src="https://img.shields.io/badge/arXiv-2611.36990-b31b1b?logo=arxiv&amp;logoColor=white"></a>
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-green?style=plastic"></a>
</p>

SODA stands for **S**elf-Supervised **O**n-Policy **D**istillation via Dual-Stream **A**uditing. It trains a video captioning model using unlabeled videos. It checks a draft caption against the video and audio, revises it, and uses the revised caption to train the model.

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

Prepare the videos listed in `data/train.jsonl` on shared storage. Training defaults to 2 nodes with 8 GPUs per node. Set `--num-nodes` and `--nproc` to match your setup. Run the command once on each node, using a different rank (starting at 0) and the same run ID and output directory.

```bash
NODE_RANK=0
QA_VOTES=--independent-qa-votes     # Default: separate seed for each task and pass
# QA_VOTES=--no-independent-qa-votes # Use backend seeds and keep all five passes
bash scripts/train.sh \
  --model /path/to/Qwen2.5-Omni-7B \
  --jsonl data/train.jsonl \
  --backend vllm_dp "$QA_VOTES" --num-nodes 2 --nproc 8 \
  --node-rank "$NODE_RANK" --run-id run_001 \
  --output /shared/soda/run_001
```

Use `--backend` to choose how Phase A generates captions and answers questions.

| Training option | How Phase A runs | QA passes | Text output limit per request |
| --- | --- | ---: | ---: |
| `--backend vllm_dp` (default) | One vLLM model per GPU | 5 | 4,096 tokens |
| `--backend hf` | One Hugging Face Transformers model per GPU | 5 | 4,096 tokens |
| `--backend vllm` | One vLLM engine per node, with the model split across GPUs | 1 (greedy) | 4,096 tokens |

The HF backend uses the same visual budget for student and teacher (151,200 pixels per frame). With `vllm_dp`, the teacher gets 302,400 pixels per frame.

Training runs for two rounds. Phase B uses the bundled ms-swift to train the LoRA adapter on node 0 using `--nproc` GPUs. The student and teacher both use up to the first 240 seconds of audio.

For `vllm_dp` and `hf`, the vote setting above applies to both initial and follow-up questions. With independent seeds, each QA task gets five seeds:

```python
task_index = 0  # First task in this QA batch
seeds = [1729 + pass_index * 1000003 + task_index for pass_index in range(5)]
# [1729, 1001732, 2001735, 3001738, 4001741]
```

Use a fresh `--output` directory when you change the backend or seed setting so Phase A regenerates its answers.

For a small single-node trial, use `--num-nodes 1 --debug --rounds 1`.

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

The [saved records](eval/records/) cover Omni-Cloze, VideoHallucer, and Video-MME v2. Recompute their scores locally:

```bash
python eval/recompute_paper_records.py
```

See the [evaluation README](eval/README.md) for the record fields and their corresponding paper metrics.

SODA is released under [Apache 2.0](LICENSE). The bundled framework has its own [license](ms-swift/LICENSE).
