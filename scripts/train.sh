#!/bin/bash
# ============================================================================
# SODA: multi-round on-policy self-distillation.
#
# Each round:
#   Phase A  Caption revision. The current model drafts a caption from the
#            base view, audits it with dual-stream self-QA + self-voting,
#            and rewrites it  ->  train_data.jsonl
#   Phase B  On-policy self-distillation with ms-swift GKD (OPSD mode): the
#            student (low-budget view + caption prompt) is trained to match the
#            teacher (video + draft + Revision QA Bank) token-by-token
#            on the revised caption  ->  LoRA checkpoint
#   Merge    LoRA is merged into the base model so the next round's Phase A
#            runs on the updated weights.
#
# Usage (shared storage, run once on each node):
#   bash scripts/train.sh --node-rank 0 --run-id run_001 --model /path/to/base
#   --num-nodes N   Number of nodes (default: 2).
#   --nproc G       GPUs per node (default: 8).
#   Give each node a rank from 0 to N-1 and use the same run id and output directory.
#   Phase A runs on all selected nodes. Phase B and merging run on node 0.
#
#   --backend vllm_dp          vLLM, one model per GPU, five QA passes (default).
#   --backend hf               Hugging Face Transformers, one model per GPU, five QA passes.
#   --backend vllm             One vLLM engine per node, one greedy QA pass.
#   --independent-qa-votes     Give each QA task and pass its own seed (default).
#   --no-independent-qa-votes  Use the backend RNG for all five QA passes.
#   Use a fresh --output directory when changing the backend or vote mode.
#   For a single-node trial: bash scripts/train.sh --num-nodes 1 --debug --rounds 1
# ============================================================================
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# Phase B's torch.distributed / deepspeed shutdown can close the stdout pipe
# that `tee` is reading; ignore SIGPIPE so the round loop keeps going.
trap '' PIPE

# Clear distributed env vars inherited from an outer launcher; otherwise vLLM
# and `swift rlhf` try to join a multi-node job that does not exist.
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE \
      GROUP_RANK GROUP_WORLD_SIZE ROLE_RANK ROLE_WORLD_SIZE ROLE_NAME \
      RDZV_BACKEND RDZV_ENDPOINT RDZV_ID \
      TORCHELASTIC_RUN_ID TORCHELASTIC_RESTART_COUNT \
      TORCHELASTIC_MAX_RESTARTS TORCHELASTIC_USE_AGENT_STORE \
      TORCHELASTIC_ERROR_FILE \
      VLLM_HOST_IP VLLM_PORT \
      || true

# ===================== Config =====================

# ---- Infrastructure ----
NPROC_PER_NODE=8
MASTER_PORT=29500
NUM_NODES="${SODA_NUM_NODES:-}"
NODE_RANK="${SODA_NODE_RANK:-0}"
RUN_ID="${SODA_RUN_ID:-}"
SYNC_TIMEOUT=86400            # max seconds a node waits at a multi-node barrier
PHASE_A_TP_SIZE=4
PHASE_A_DP_SIZE=1

# ---- Paths ----
MODEL="./ckpts/Qwen2.5-Omni-7B"
JSONL_PATH="./data/train.jsonl"
OUTPUT_DIR="./outputs/soda"

# ---- On-policy rounds ----
TOTAL_ROUNDS=2

# ---- LoRA ----
LORA_RANK=64
LORA_ALPHA=128
TARGET_MODULES="q_proj k_proj v_proj o_proj"

# ---- Phase B teacher weights ----
#   dynamic : teacher = current student weights under stop-gradient
#   frozen  : teacher = base model (ms-swift disables the LoRA adapter)
TEACHER_MODE=frozen

# ---- Distillation loss (ms-swift GKD) ----
# beta: 0 = forward KL, 1 = reverse KL, in between = generalized JSD.
JSD_BETA=0.7
KL_TEMPERATURE=1.0

# ---- Phase B training (1 epoch per round) ----
LR=5e-5
PER_DEVICE_BS=2
GRAD_ACCUM=1
WARMUP=0.05
MAX_LENGTH=32768
MAX_COMPLETION=4096

# ---- Student (low-budget) video / audio view, shared by Phase A and B ----
VIDEO_MAX_PIXELS=151200
FPS=1.0
FPS_MAX_FRAMES=100
USE_AUDIO_IN_VIDEO=1
AUDIO_SAMPLE_RATE=16000
AUDIO_MAX_SECONDS=240.0
AUDIO_SILENCE_SEC=1.0

# ---- Phase A: drafting ----
MAX_CAPTION_TOKENS=4096
CAPTION_DO_SAMPLE=1
CAPTION_TEMPERATURE=0.7
CAPTION_MIN_TOKENS=80
TEACHER_MAX_TOKENS=4096
TEACHER_QA_MAX_TOKENS=4096

# ---- Phase A: dual-stream auditing ----
# Caption QA stream: one question per taxonomy dimension, generated from the
# draft caption. Video QA stream ("both"): dimensions skipped by the caption
# stream or with low vote agreement are re-asked directly from the video.
QUESTIONS_PER_VIDEO=28
USE_MODEL_QGEN=1
QGEN_MAX_NEW_TOKENS=4096
QGEN_MODE=both                # both | caption (single-stream) | video
QGEN_PIVOT_AGREEMENT=0.6
QGEN_PIVOT_MAX_DIMS=8

# ---- Phase A: self-voting ----
# Each audit question is answered K times on the high-budget view; only
# answers with agreement >= TAU (and not "uncertain") enter the Revision QA Bank.
TEACHER_QA_N_SAMPLES=5
QA_SEED_FLAG=--independent-qa-votes
TEACHER_QA_TEMPERATURE=0.7
TEACHER_QA_TOP_P=0.95
TEACHER_QA_MIN_AGREEMENT=0.6

# ---- Phase A: teacher (high-budget) view ----
# Teacher view: 2x pixels, same fps/frame cap and audio window.
TEACHER_MAX_PIXELS=302400
TEACHER_FPS=1.0
TEACHER_AUDIO_MAX_SECONDS="$AUDIO_MAX_SECONDS"

# ---- Phase A: inference backend ----
#   hf      : optional HF transformers backend
#   vllm_dp : default; one vLLM engine (TP=1) per GPU
#   vllm    : single vLLM engine with TP=PHASE_A_TP_SIZE (TP must divide the
#             number of attention heads; 28 for Qwen2.5-Omni-7B)
PHASE_A_BACKEND=vllm_dp
PHASE_A_PREP_THREADS=4        # per-worker video/audio decode threads (vllm_dp)

# ---- Phase A: vLLM (vllm / vllm_dp only) ----
VLLM_MAX_MODEL_LEN=32768
VLLM_MAX_NUM_SEQS=16
VLLM_GPU_MEM=0.80

# ---- Misc ----
PREPARE_LIMIT=""
DEBUG_MODE=0

# ===================== CLI =====================

while [[ $# -gt 0 ]]; do
  case "$1" in
    --help|-h) sed -n '2,/^set -euo/{ /^set -euo/!p; }' "$0"; exit 0 ;;
    --rounds)        TOTAL_ROUNDS="$2";    shift 2 ;;
    --model)         MODEL="$2";           shift 2 ;;
    --jsonl)         JSONL_PATH="$2";      shift 2 ;;
    --output)        OUTPUT_DIR="$2";      shift 2 ;;
    --limit)         PREPARE_LIMIT="--limit $2"; shift 2 ;;
    --random-limit)  PREPARE_LIMIT="--random-limit $2"; shift 2 ;;
    --nproc)         NPROC_PER_NODE="$2"; shift 2 ;;
    --independent-qa-votes|--no-independent-qa-votes) QA_SEED_FLAG="$1"; shift ;;
    --backend)       PHASE_A_BACKEND="$2"; shift 2 ;;
    --teacher)       TEACHER_MODE="$2";    shift 2 ;;
    --debug)         DEBUG_MODE=1;         shift 1 ;;
    --debug-n)       DEBUG_MODE=1; DEBUG_N_OVERRIDE="$2"; shift 2 ;;
    --num-nodes)     NUM_NODES="$2";       shift 2 ;;
    --node-rank)     NODE_RANK="$2";       shift 2 ;;
    --run-id)        RUN_ID="$2";          shift 2 ;;
    *)               echo "Unknown arg: $1"; exit 1 ;;
  esac
done

if [[ "$DEBUG_MODE" -eq 1 ]]; then
  NUM_NODES="${NUM_NODES:-1}"
fi
NUM_NODES="${NUM_NODES:-2}"

if [[ "$NUM_NODES" -gt 1 && -z "$RUN_ID" ]]; then
  echo "ERROR: multi-node runs need a run id shared by all nodes (SODA_RUN_ID or --run-id)."
  exit 1
fi

if [[ "$DEBUG_MODE" -eq 1 ]]; then
  # Every rank needs at least one sample, otherwise Phase B stops at step 0.
  MIN_DEBUG_N=$(( NPROC_PER_NODE * PER_DEVICE_BS * GRAD_ACCUM + NPROC_PER_NODE ))
  DEBUG_N="${DEBUG_N_OVERRIDE:-$MIN_DEBUG_N}"
  OUTPUT_DIR="./outputs/debug_soda"
  PREPARE_LIMIT="--random-limit ${DEBUG_N}"
  QUESTIONS_PER_VIDEO=3
  TEACHER_QA_N_SAMPLES=2
  echo "[debug] ${DEBUG_N} random samples, ${TOTAL_ROUNDS} round(s), output -> ${OUTPUT_DIR}"
fi

case "$TEACHER_MODE" in
  dynamic) TEACHER_FLAG="" ;;
  frozen)  TEACHER_FLAG="--teacher_model ${MODEL}" ;;
  *)       echo "Unknown --teacher ${TEACHER_MODE} (expected dynamic|frozen)"; exit 1 ;;
esac

# ===================== Environment =====================

# Use the vendored ms-swift (with the OPSD changes) even if another ms-swift
# is installed in the environment.
export PYTHONPATH="${REPO_ROOT}/ms-swift:${REPO_ROOT}:${PYTHONPATH:-}"
export USE_AUDIO_IN_VIDEO VIDEO_MAX_PIXELS FPS_MAX_FRAMES
export ENABLE_AUDIO_OUTPUT=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENGINE_ITERATION_TIMEOUT_S=86400
export VLLM_TP_SIZE="$PHASE_A_TP_SIZE"
export VLLM_DP_SIZE="$PHASE_A_DP_SIZE"
export OMP_NUM_THREADS=8
export NPROC_PER_NODE
export TRANSFORMERS_VERBOSITY=error
export TOKENIZERS_PARALLELISM=false
export VLLM_LOGGING_LEVEL=INFO
export VLLM_CONFIGURE_LOGGING=0
export HF_HUB_VERBOSITY=error
export DATASETS_VERBOSITY=error
export PYTHONWARNINGS="ignore::FutureWarning,ignore::UserWarning"
export PYTHONUNBUFFERED=1

mkdir -p "$OUTPUT_DIR"
if [[ "$NUM_NODES" -gt 1 ]]; then
  LOG_FILE="${OUTPUT_DIR}/train_node${NODE_RANK}.log"
else
  LOG_FILE="${OUTPUT_DIR}/train.log"
fi
: > "$LOG_FILE"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "================================================"
echo " SODA on-policy self-distillation"
echo "================================================"
echo "  Started : $(date '+%Y-%m-%d %H:%M:%S')"
echo "  Rounds  : ${TOTAL_ROUNDS}"
echo "  Nodes   : ${NUM_NODES} (this is node ${NODE_RANK}${RUN_ID:+, run ${RUN_ID}})"
echo "  GPUs    : ${NPROC_PER_NODE} per node (Phase B on node 0 only)"
echo "  Model   : ${MODEL}"
echo "  Data    : ${JSONL_PATH}"
echo "  Output  : ${OUTPUT_DIR}"
echo "  LoRA    : r=${LORA_RANK} alpha=${LORA_ALPHA}"
echo "  Teacher : ${TEACHER_MODE}"
echo "  QA      : ${TEACHER_QA_N_SAMPLES} passes, ${QA_SEED_FLAG}, agreement ${TEACHER_QA_MIN_AGREEMENT}"
echo "  Loss    : JSD(beta=${JSD_BETA}, T=${KL_TEMPERATURE})"
echo "  Log     : ${LOG_FILE}"
echo "================================================"

CURRENT_MODEL="$MODEL"
PHASE_A_MODEL="$MODEL"

find_last_ckpt() {
  local dir="$1" ckpt
  ckpt=$(ls -d "${dir}"/v*-*/checkpoint-* 2>/dev/null | sort -V | tail -1 || true)
  if [[ -z "$ckpt" ]]; then
    ckpt=$(ls -d "${dir}"/checkpoint-* 2>/dev/null | sort -V | tail -1 || true)
  fi
  echo "$ckpt"
}

# Multi-node barrier: wait for a sentinel file, giving up if node 0 aborted.
wait_for() {
  local target="$1" sync_dir="$2" waited=0
  echo "  [node ${NODE_RANK}] waiting for $(basename "$target")"
  while [[ ! -f "$target" ]]; do
    if [[ -f "${sync_dir}/abort" ]]; then
      echo "  [node ${NODE_RANK}] node 0 aborted the run"; exit 1
    fi
    if [[ "$waited" -ge "$SYNC_TIMEOUT" ]]; then
      echo "  [node ${NODE_RANK}] timed out waiting for ${target}"; exit 1
    fi
    sleep 10; waited=$((waited + 10))
  done
}

run_phase_a() {
  local jsonl="$1" output="$2" log="$3"; shift 3
  python -m soda.prepare_swift_data \
        --model "$PHASE_A_MODEL" \
        --jsonl "$jsonl" \
        --output "$output" \
        --backend "$PHASE_A_BACKEND" \
        --num-gpus "$NPROC_PER_NODE" \
        --prep-threads "$PHASE_A_PREP_THREADS" \
        --download-workers 64 \
        --fps "$FPS" \
        --max-pixels "$VIDEO_MAX_PIXELS" \
        --max-frames "$FPS_MAX_FRAMES" \
        --use-audio "$USE_AUDIO_IN_VIDEO" \
        --audio-sample-rate "$AUDIO_SAMPLE_RATE" \
        --audio-max-seconds "$AUDIO_MAX_SECONDS" \
        --audio-silence-sec "$AUDIO_SILENCE_SEC" \
        --max-caption-tokens "$MAX_CAPTION_TOKENS" \
        --caption-do-sample "$CAPTION_DO_SAMPLE" \
        --caption-temperature "$CAPTION_TEMPERATURE" \
        --caption-min-tokens "$CAPTION_MIN_TOKENS" \
        --teacher-max-tokens "$TEACHER_MAX_TOKENS" \
        --teacher-qa-max-tokens "$TEACHER_QA_MAX_TOKENS" \
        --teacher-qa-n-samples "$TEACHER_QA_N_SAMPLES" \
        "$QA_SEED_FLAG" \
        --teacher-qa-temperature "$TEACHER_QA_TEMPERATURE" \
        --teacher-qa-top-p "$TEACHER_QA_TOP_P" \
        --teacher-qa-min-agreement "$TEACHER_QA_MIN_AGREEMENT" \
        --teacher-max-pixels "$TEACHER_MAX_PIXELS" \
        --teacher-fps "$TEACHER_FPS" \
        --teacher-audio-max-seconds "$TEACHER_AUDIO_MAX_SECONDS" \
        --questions-per-video "$QUESTIONS_PER_VIDEO" \
        --use-model-qgen "$USE_MODEL_QGEN" \
        --qgen-max-new-tokens "$QGEN_MAX_NEW_TOKENS" \
        --qgen-mode "$QGEN_MODE" \
        --qgen-pivot-agreement "$QGEN_PIVOT_AGREEMENT" \
        --qgen-pivot-max-dims "$QGEN_PIVOT_MAX_DIMS" \
        --vllm-max-model-len "$VLLM_MAX_MODEL_LEN" \
        --vllm-max-num-seqs "$VLLM_MAX_NUM_SEQS" \
        --vllm-gpu-mem "$VLLM_GPU_MEM" \
        --lora-rank "$LORA_RANK" \
        "$@" \
    2>&1 | tee "$log" || {
        echo "  [Phase A] failed; stopping this run"
        touch "${SYNC_DIR}/abort"
        return 1
      }
}

for round in $(seq 1 "${TOTAL_ROUNDS}"); do
  ROUND_DIR="${OUTPUT_DIR}/round_${round}"
  DATA_FILE="${ROUND_DIR}/train_data.jsonl"
  SYNC_DIR="${ROUND_DIR}/.sync_${RUN_ID}"
  MERGED_DIR="${ROUND_DIR}/merged"
  mkdir -p "$ROUND_DIR" "$SYNC_DIR"

  echo ""
  echo "=== Round ${round}/${TOTAL_ROUNDS}: Phase A (caption revision) ==="
  echo "  Generation model: ${PHASE_A_MODEL}"
  echo "  Backend         : ${PHASE_A_BACKEND}"
  echo "  Output          : ${DATA_FILE}"

  # ---- Phase A ----
  if [[ -s "$DATA_FILE" ]]; then
    echo "  ${DATA_FILE} exists; skipping Phase A."
  elif [[ "$NUM_NODES" -eq 1 ]]; then
    run_phase_a "$JSONL_PATH" "$DATA_FILE" "${ROUND_DIR}/phase_a.log" ${PREPARE_LIMIT}
  else
    mkdir -p "$SYNC_DIR"
    SHARD_DIR="${ROUND_DIR}/shards"
    NODE_DIR="${ROUND_DIR}/node_${NODE_RANK}"
    mkdir -p "$NODE_DIR"
    if [[ "$NODE_RANK" -eq 0 ]]; then
      python -m soda.shard split "$JSONL_PATH" --num-shards "$NUM_NODES" \
          --output-dir "$SHARD_DIR" ${PREPARE_LIMIT}
      touch "${SYNC_DIR}/shards_ready"
    else
      wait_for "${SYNC_DIR}/shards_ready" "$SYNC_DIR"
    fi

    run_phase_a "${SHARD_DIR}/shard_${NODE_RANK}.jsonl" "${NODE_DIR}/train_data.jsonl" \
        "${NODE_DIR}/phase_a.log"
    touch "${SYNC_DIR}/phase_a_done_${NODE_RANK}"

    if [[ "$NODE_RANK" -eq 0 ]]; then
      NODE_OUTPUTS=()
      for k in $(seq 0 $((NUM_NODES - 1))); do
        wait_for "${SYNC_DIR}/phase_a_done_${k}" "$SYNC_DIR"
        NODE_OUTPUTS+=("${ROUND_DIR}/node_${k}/train_data.jsonl")
      done
      python -m soda.shard merge --inputs "${NODE_OUTPUTS[@]}" --output "$DATA_FILE"
    fi
  fi

  # ---- Non-zero nodes: wait for node 0 to finish Phase B + merge ----
  if [[ "$NODE_RANK" -ne 0 ]]; then
    wait_for "${SYNC_DIR}/round_done" "$SYNC_DIR"
    if [[ -f "$MERGED_DIR/config.json" ]]; then PHASE_A_MODEL="$MERGED_DIR"; else PHASE_A_MODEL="$MODEL"; fi
    continue
  fi

  if [[ ! -s "$DATA_FILE" ]]; then
    echo "ERROR: Phase A produced an empty dataset. Aborting."
    if [[ "$NUM_NODES" -gt 1 ]]; then touch "${SYNC_DIR}/abort"; fi
    exit 1
  fi

  N_SAMPLES=$(wc -l < "$DATA_FILE")
  EFFECTIVE_BATCH=$((NPROC_PER_NODE * PER_DEVICE_BS * GRAD_ACCUM))
  MAX_STEPS=$(( (N_SAMPLES + EFFECTIVE_BATCH - 1) / EFFECTIVE_BATCH ))
  if [[ "$MAX_STEPS" -lt 1 ]]; then MAX_STEPS=1; fi

  echo ""
  echo "=== Round ${round}/${TOTAL_ROUNDS}: Phase B (self-distillation) ==="
  echo "  Steps: ${MAX_STEPS} (samples=${N_SAMPLES}, effective batch=${EFFECTIVE_BATCH})"

  # ---- Phase B ----
  # Phase B always trains a LoRA on top of the ORIGINAL base model, resuming
  # from the previous round's adapter. Student and teacher see the same video
  # and differ in their text context (caption prompt vs. draft + Revision QA Bank).
  LAST_CKPT=$(find_last_ckpt "$ROUND_DIR")
  if [[ -n "$LAST_CKPT" ]]; then
    echo "  ${LAST_CKPT} exists; skipping Phase B."
  else
    ADAPTERS_FLAG=""
    if [[ "$round" -gt 1 ]]; then
      PREV_CKPT=$(find_last_ckpt "${OUTPUT_DIR}/round_$((round - 1))")
      if [[ -n "$PREV_CKPT" ]]; then
        ADAPTERS_FLAG="--adapters ${PREV_CKPT}"
        echo "  Resuming LoRA from: ${PREV_CKPT}"
      fi
    fi

    SODA_TRAIN_AUDIO_MAX_SECONDS="$AUDIO_MAX_SECONDS" \
    NNODES=1 NODE_RANK=0 MASTER_ADDR=127.0.0.1 MASTER_PORT="$MASTER_PORT" \
    python -m swift.cli.main rlhf \
        --rlhf_type gkd \
        --model "$MODEL" \
        ${TEACHER_FLAG} \
        ${ADAPTERS_FLAG} \
        --dataset "$DATA_FILE" \
        --tuner_type lora \
        --lora_rank "$LORA_RANK" \
        --lora_alpha "$LORA_ALPHA" \
        --target_modules $TARGET_MODULES \
        --freeze_vit true \
        --freeze_aligner true \
        --torch_dtype bfloat16 \
        --attn_impl flash_attn \
        --max_steps "$MAX_STEPS" \
        --learning_rate "$LR" \
        --per_device_train_batch_size "$PER_DEVICE_BS" \
        --gradient_accumulation_steps "$GRAD_ACCUM" \
        --warmup_ratio "$WARMUP" \
        --lr_scheduler_type cosine \
        --max_length "$MAX_LENGTH" \
        --max_completion_length "$MAX_COMPLETION" \
        --beta "$JSD_BETA" \
        --temperature "$KL_TEMPERATURE" \
        --lmbda 0.0 \
        --seq_kd false \
        --gradient_checkpointing true \
        --deepspeed zero2 \
        --logging_steps 5 \
        --save_steps 99999 \
        --save_total_limit 1 \
        --output_dir "$ROUND_DIR" \
        --dataloader_num_workers 4 \
        --report_to tensorboard \
        --log_level warning \
        --disable_tqdm false \
        2>&1 || {
          echo "  [Phase B] swift rlhf exited with non-zero status; checking for a checkpoint anyway"
        }
    LAST_CKPT=$(find_last_ckpt "$ROUND_DIR")
  fi

  if [[ -z "$LAST_CKPT" ]]; then
    echo "ERROR: no checkpoint found in ${ROUND_DIR}"; touch "${SYNC_DIR}/abort" 2>/dev/null || true; exit 1
  else
    CURRENT_MODEL="$LAST_CKPT"
    echo "  Round ${round} LoRA: ${LAST_CKPT}"
    # Merge LoRA into a full model so the next Phase A loads plain weights.
    if [[ ! -f "$MERGED_DIR/config.json" ]]; then
      echo ""
      echo "=== Round ${round}/${TOTAL_ROUNDS}: merge LoRA -> ${MERGED_DIR} ==="
      python3 soda/merge_lora.py \
          --base_model "$MODEL" \
          --lora "$LAST_CKPT" \
          --output_dir "$MERGED_DIR" \
        2>&1 || echo "  [Merge] FAILED"
    fi
  fi
  if [[ -f "$MERGED_DIR/config.json" ]]; then
    PHASE_A_MODEL="$MERGED_DIR"
  else
    PHASE_A_MODEL="$MODEL"
    echo "ERROR: merge failed; stopping experiment"; touch "${SYNC_DIR}/abort" 2>/dev/null || true; exit 1
  fi
  if [[ "$NUM_NODES" -gt 1 ]]; then touch "${SYNC_DIR}/round_done"; fi
done

echo ""
echo "================================================"
echo " All ${TOTAL_ROUNDS} rounds complete on node ${NODE_RANK}."
if [[ "$NODE_RANK" -eq 0 ]]; then
  echo " Final LoRA  : ${CURRENT_MODEL}"
  echo " Final merged: ${PHASE_A_MODEL}"
fi
echo "================================================"
