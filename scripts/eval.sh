#!/bin/bash
# ===========================================================================
# Evaluation pipeline for the benchmarks reported in the SODA paper.
#
#   Caption fidelity (LLM judge): omni_cloze, vcapsbench_omni, ugc_videocap
#   General video QA (no judge) : videohallucer, videomme_v2
#
# Steps:
#   1. Build per-benchmark input JSONLs from data/benchmarks/
#   2. Run inference (HF backend by default)
#   3. Score. Caption benchmarks need an OpenAI-compatible judge endpoint:
#        export JUDGE_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
#        export JUDGE_API_KEY=...
#
# Usage:
#   bash scripts/eval.sh --model ./ckpts/Qwen2.5-Omni-7B
#   bash scripts/eval.sh --model ./ckpts/Qwen2.5-Omni-7B --lora outputs/soda/round_2/v0-xxx/checkpoint-xxx
#   bash scripts/eval.sh --model outputs/soda/round_2/merged
#   bash scripts/eval.sh --only omni_cloze,vcapsbench_omni
#   bash scripts/eval.sh --skip-infer          # re-score existing outputs
# ===========================================================================
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# ===================== Config =====================

MODEL="./ckpts/Qwen2.5-Omni-7B"
LORA_PATH=""
NUM_GPUS=8
EVAL_DIR="./outputs/eval"
BENCH_ROOT="./data/benchmarks"
MAX_NEW_TOKENS=2048
USE_AUDIO=1
GPU_MEM=0.85
MAX_MODEL_LEN=81920
JUDGE_MODEL="gemini-2.5-pro"
MAX_JUDGE_WORKERS=100

# "hf" (transformers, robust) or "vllm" (faster; vLLM's multimodal processor
# can hang on a few Qwen2.5-Omni edge cases, notably in VCapsBench-Omni).
BACKEND="hf"

SKIP_INFER=0
SKIP_SCORE=0
ONLY_BENCH=""

# ===================== CLI =====================

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)       MODEL="$2";          shift 2 ;;
    --lora)        LORA_PATH="$2";      shift 2 ;;
    --num-gpus)    NUM_GPUS="$2";       shift 2 ;;
    --output)      EVAL_DIR="$2";       shift 2 ;;
    --bench-root)  BENCH_ROOT="$2";     shift 2 ;;
    --only)        ONLY_BENCH="$2";     shift 2 ;;
    --judge)       JUDGE_MODEL="$2";    shift 2 ;;
    --backend)     BACKEND="$2";        shift 2 ;;
    --skip-infer)  SKIP_INFER=1;        shift 1 ;;
    --skip-score)  SKIP_SCORE=1;        shift 1 ;;
    --max-tokens)  MAX_NEW_TOKENS="$2"; shift 2 ;;
    --gpu-mem)     GPU_MEM="$2";        shift 2 ;;
    *)             echo "Unknown arg: $1"; exit 1 ;;
  esac
done

_should_run() {
  [[ -z "$ONLY_BENCH" ]] && return 0
  IFS=',' read -ra _BENCHES <<< "$ONLY_BENCH"
  for b in "${_BENCHES[@]}"; do
    [[ "$b" == "$1" ]] && return 0
  done
  return 1
}

if [[ "$BACKEND" == "hf" ]]; then
  INFER_MODULE="soda.eval.run_inference_hf"
else
  INFER_MODULE="soda.eval.run_inference"
fi

# ===================== Environment =====================

export USE_AUDIO_IN_VIDEO="${USE_AUDIO}"
export VIDEO_MAX_PIXELS=151200
export FPS_MAX_FRAMES=100
export ENABLE_AUDIO_OUTPUT=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENGINE_ITERATION_TIMEOUT_S=86400
export OMP_NUM_THREADS=8
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export TRANSFORMERS_VERBOSITY=error
export TOKENIZERS_PARALLELISM=false
export VLLM_LOGGING_LEVEL=WARNING
export VLLM_CONFIGURE_LOGGING=0
export HF_HUB_VERBOSITY=error
export PYTHONWARNINGS="ignore::FutureWarning,ignore::UserWarning"
export PYTHONUNBUFFERED=1

LORA_ARG=""
MODEL_TAG=$(basename "$MODEL")
if [[ -n "$LORA_PATH" ]]; then
  LORA_ARG="--lora $LORA_PATH"
  MODEL_TAG="${MODEL_TAG}+$(basename "$LORA_PATH")"
fi
TAG_DIR="${EVAL_DIR}/${MODEL_TAG}"
mkdir -p "$TAG_DIR"

LOG_FILE="${TAG_DIR}/eval_${ONLY_BENCH:+${ONLY_BENCH//,/+}_}$(date '+%Y%m%d_%H%M%S').log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "========================================================"
echo " SODA evaluation — $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================================"
echo "  Model   : ${MODEL}"
echo "  LoRA    : ${LORA_PATH:-none}"
echo "  GPUs    : ${NUM_GPUS}"
echo "  Output  : ${TAG_DIR}"
echo "  Judge   : ${JUDGE_MODEL} @ ${JUDGE_BASE_URL:-https://api.openai.com/v1}"
echo "  Backend : ${BACKEND}"
echo "  Only    : ${ONLY_BENCH:-all}"
echo ""

# ===================== Step 1: prepare inputs =====================

echo ">>> Step 1: preparing eval inputs"
PREP_ARGS="--root ${BENCH_ROOT} --output ${TAG_DIR}"
if [[ -n "$ONLY_BENCH" ]]; then
  PREP_ARGS="$PREP_ARGS --only ${ONLY_BENCH//,/ }"
fi
python3 -m soda.eval.prepare_eval_inputs $PREP_ARGS
echo ""

# ===================== Step 2: inference =====================

infer() {
  local bench="$1" max_new="$2"
  local input="${TAG_DIR}/${bench}_input.jsonl"
  [[ -f "$input" ]] || return 0
  echo "  [${bench}] inference (backend=${BACKEND}, max_new_tokens=${max_new})"
  python3 -m "$INFER_MODULE" \
    --input "$input" \
    --output "${TAG_DIR}/${bench}_output.jsonl" \
    --model "$MODEL" $LORA_ARG \
    --num-gpus "$NUM_GPUS" \
    --max-new-tokens "$max_new" \
    --use-audio "$USE_AUDIO" \
    --gpu-mem "$GPU_MEM" \
    --max-model-len "$MAX_MODEL_LEN"
  echo ""
}

if [[ "$SKIP_INFER" -eq 0 ]]; then
  echo ">>> Step 2: inference"
  _should_run omni_cloze      && infer omni_cloze      "$MAX_NEW_TOKENS"
  _should_run vcapsbench_omni && infer vcapsbench_omni "$MAX_NEW_TOKENS"
  _should_run ugc_videocap    && infer ugc_videocap    "$MAX_NEW_TOKENS"
  # Yes/no and multiple-choice answers are 1-2 tokens.
  _should_run videohallucer   && infer videohallucer   16
  _should_run videomme_v2     && infer videomme_v2     16
fi

# ===================== Step 3: scoring =====================

if [[ "$SKIP_SCORE" -eq 0 ]]; then
  echo ">>> Step 3: scoring"

  if _should_run omni_cloze && [[ -f "${TAG_DIR}/omni_cloze_output.jsonl" ]]; then
    echo "  [omni_cloze] scoring (judge=${JUDGE_MODEL})"
    python3 -m soda.eval.score_omni_cloze \
      --input "${TAG_DIR}/omni_cloze_output.jsonl" \
      --output "${TAG_DIR}/omni_cloze_scores.json" \
      --judge "$JUDGE_MODEL" \
      --max-workers "$MAX_JUDGE_WORKERS"
  fi

  if _should_run vcapsbench_omni && [[ -f "${TAG_DIR}/vcapsbench_omni_output.jsonl" ]]; then
    echo "  [vcapsbench_omni] scoring (judge=${JUDGE_MODEL})"
    python3 -m soda.eval.score_vcapsbench_omni \
      --input "${TAG_DIR}/vcapsbench_omni_output.jsonl" \
      --output "${TAG_DIR}/vcapsbench_omni_scores.json" \
      --judge "$JUDGE_MODEL" \
      --max-workers "$MAX_JUDGE_WORKERS"
  fi

  if _should_run ugc_videocap && [[ -f "${TAG_DIR}/ugc_videocap_output.jsonl" ]]; then
    echo "  [ugc_videocap] scoring (judge=${JUDGE_MODEL})"
    python3 -m soda.eval.score_ugc_videocap \
      --input "${TAG_DIR}/ugc_videocap_output.jsonl" \
      --data-dir "${BENCH_ROOT}/UGC-VideoCap" \
      --output "${TAG_DIR}/ugc_videocap_scores.json" \
      --judge "$JUDGE_MODEL" \
      --max-workers "$MAX_JUDGE_WORKERS"
  fi

  if _should_run videohallucer && [[ -f "${TAG_DIR}/videohallucer_output.jsonl" ]]; then
    echo "  [videohallucer] scoring"
    python3 -m soda.eval.score_videohallucer \
      --input "${TAG_DIR}/videohallucer_output.jsonl" \
      --output "${TAG_DIR}/videohallucer_scores.json"
  fi

  if _should_run videomme_v2 && [[ -f "${TAG_DIR}/videomme_v2_output.jsonl" ]]; then
    echo "  [videomme_v2] scoring"
    python3 -m soda.eval.score_videomme_v2 \
      --input "${TAG_DIR}/videomme_v2_output.jsonl" \
      --output "${TAG_DIR}/videomme_v2_scores.json"
  fi
fi

echo ""
echo "========================================================"
echo "  Evaluation complete — results in ${TAG_DIR}"
echo "  Log: ${LOG_FILE}"
echo "========================================================"
