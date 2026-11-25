#!/usr/bin/env python3
"""HuggingFace-backend inference for the eval JSONLs.

Drop-in replacement for ``soda.eval.run_inference`` (vLLM DP) for cases
where vLLM v1's multi-modal processor deadlocks on bad samples
(e.g. VCapsBench: ``Failed to apply Qwen2_5OmniProcessor`` -> engine
hangs in ``outputs_queue.get()``).

Splits the input JSONL across N GPUs (round-robin), each worker:
  * loads ``Qwen2_5OmniForConditionalGeneration`` via ``transformers``
  * runs ``model.generate`` per sample (try/except so a bad sample only
    skips itself; never blocks the rest)
  * writes per-GPU JSONL chunk to a temp dir

Main process aggregates and merges into the same output schema as
``run_inference.py``::

    {"id", "benchmark", "video_path", "model_output", "meta", ["error"]}

Usage::

    python -m soda.eval.run_inference_hf \
        --input  outputs/eval/vcapsbench_input.jsonl \
        --output outputs/eval/vcapsbench_output.jsonl \
        --model  /path/to/Qwen2_5-Omni-7B \
        --num-gpus 8 \
        --use-audio 1
"""
from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import os
import sys
import tempfile
import time
from pathlib import Path

logger = logging.getLogger(__name__)


_DEFAULT_SYSTEM = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba "
    "Group, capable of perceiving auditory and visual inputs, as well as "
    "generating text and speech."
)


# -----------------------------------------------------------------------
# Worker process: one GPU, one chunk
# -----------------------------------------------------------------------

def _worker(
    gpu_id: int,
    ckpt: str,
    lora_path: str | None,
    tasks: list[dict],
    use_audio: bool,
    fps: float | None,
    max_frames: int | None,
    max_pixels: int | None,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
    seed: int,
    audio_fallback: bool,
    out_path: str,
    log_path: str,
    counter,
    error_counter,
):
    """One GPU = one process = one HF model instance."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTHONWARNINGS", "ignore")

    # Redirect stdout/stderr to a per-worker log so the parent console
    # only shows the tqdm bar.
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    log_fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.dup2(log_fd, 1)
    os.dup2(log_fd, 2)
    os.close(log_fd)

    import warnings  # noqa: PLC0415
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    for name in ("transformers", "qwen_omni_utils", "qwen_vl_utils",
                 "torchvision", "av", "PIL", "urllib3", "filelock", "fsspec",
                 "accelerate", "torch"):
        logging.getLogger(name).setLevel(logging.ERROR)

    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415

    torch.manual_seed(seed)
    np.random.seed(seed)

    from transformers import AutoConfig, AutoProcessor  # noqa: PLC0415

    # Pick the right model class based on the checkpoint's config.json.
    # Qwen3-Omni (e.g. Qwen3-Omni-30B-A3B-Instruct) and Qwen2.5-Omni use
    # different config trees -- loading a Qwen3-Omni ckpt with the
    # Qwen2_5Omni* class leaves ``config.talker_config`` as a plain dict
    # (instead of a PretrainedConfig), which then crashes inside
    # GenerationConfig.from_model_config with
    # ``AttributeError: 'dict' object has no attribute 'to_dict'``.
    # Mirrors the logic in soda/hf_backend.py.
    _cfg = AutoConfig.from_pretrained(ckpt, trust_remote_code=True)
    _mt = (getattr(_cfg, "model_type", "") or "").lower()
    _archs = [a.lower() for a in (getattr(_cfg, "architectures", None) or [])]
    _is_qwen3_omni = (
        "qwen3_omni" in _mt
        or "qwen3-omni" in _mt
        or any("qwen3omni" in a or "qwen3_omni" in a for a in _archs)
    )

    _QwenOmniModel = None
    if _is_qwen3_omni:
        try:
            from transformers import (  # noqa: PLC0415
                Qwen3OmniMoeForConditionalGeneration as _QwenOmniModel,
            )
        except ImportError:
            try:
                from transformers import (  # noqa: PLC0415
                    Qwen3OmniForConditionalGeneration as _QwenOmniModel,
                )
            except ImportError:
                _QwenOmniModel = None
    if _QwenOmniModel is None:
        try:
            from transformers import (  # noqa: PLC0415
                Qwen2_5OmniForConditionalGeneration as _QwenOmniModel,
            )
        except ImportError:
            from transformers import Qwen2_5OmniModel as _QwenOmniModel  # type: ignore  # noqa: PLC0415

    print(
        f"[GPU {gpu_id}] loading {os.path.basename(ckpt)} "
        f"(lora={'yes' if lora_path else 'no'}, n_tasks={len(tasks)}, "
        f"model_class={_QwenOmniModel.__name__})",
        flush=True,
    )

    processor = AutoProcessor.from_pretrained(ckpt, trust_remote_code=True)
    # Pass the already-parsed config explicitly: this prevents the model
    # ctor from re-deserializing config.json with the wrong nested-config
    # class (Qwen3-Omni's talker_config / thinker_config schemas differ
    # from Qwen2.5-Omni's).
    model = _QwenOmniModel.from_pretrained(
        ckpt,
        config=_cfg,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="auto",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model.eval()
    if hasattr(model, "disable_talker"):
        try:
            model.disable_talker()
        except Exception:
            pass

    # Optional LoRA adapter
    if lora_path:
        try:
            from peft import PeftModel  # noqa: PLC0415
            model = PeftModel.from_pretrained(model, lora_path)
            model.eval()
            print(f"[GPU {gpu_id}] LoRA adapter loaded from {lora_path}", flush=True)
        except Exception as e:
            print(f"[GPU {gpu_id}] WARNING: failed to load LoRA: {e}", flush=True)

    print(f"[GPU {gpu_id}] model ready, starting inference", flush=True)

    from qwen_omni_utils import process_mm_info  # noqa: PLC0415

    out_f = open(out_path, "w", encoding="utf-8")
    t_start = time.time()

    for task in tasks:
        t_idx = int(task["idx"])
        video_path = task.get("video_path")
        user_text = task["user_text"]
        sys_prompt = task.get("system_prompt") or _DEFAULT_SYSTEM
        max_new = int(task.get("max_new_tokens", max_new_tokens))

        # Build content parts
        content_parts: list[dict] = []
        if video_path:
            video_part: dict = {"type": "video", "video": video_path}
            if fps is not None:
                video_part["fps"] = fps
            if max_frames is not None:
                video_part["max_frames"] = int(max_frames)
            if max_pixels is not None:
                video_part["max_pixels"] = int(max_pixels)
            content_parts.append(video_part)
        content_parts.append({"type": "text", "text": user_text})

        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": sys_prompt}],
            },
            {"role": "user", "content": content_parts},
        ]

        caption = ""
        err: str | None = None
        tb = ""

        # Try with audio first (if requested), fall back to no-audio if it fails.
        attempts: list[bool] = [use_audio] if not audio_fallback else (
            [True, False] if use_audio else [False]
        )

        for attempt_audio in attempts:
            try:
                text = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                )
                audios, images, videos = process_mm_info(
                    messages, use_audio_in_video=attempt_audio,
                )
                inputs = processor(
                    text=text,
                    audio=audios,
                    images=images,
                    videos=videos,
                    return_tensors="pt",
                    padding=True,
                    use_audio_in_video=attempt_audio,
                )
                inputs = inputs.to(model.device)

                # Cast floating-point tensors (audio input_features, pixel
                # values, ...) to the model's dtype. Qwen3-Omni-MoE's
                # audio_tower / vision_tower are bf16 but the processor
                # returns fp32 features; without this cast the first conv
                # crashes with: "Input type (float) and bias type
                # (c10::BFloat16) should be the same". Integer tensors
                # (input_ids, attention_mask, feature_attention_mask, ...)
                # MUST stay in their original dtype.
                _model_dtype = getattr(model, "dtype", None) or next(
                    model.parameters()
                ).dtype
                for _k, _v in list(inputs.items()):
                    if (
                        isinstance(_v, torch.Tensor)
                        and _v.is_floating_point()
                        and _v.dtype != _model_dtype
                    ):
                        inputs[_k] = _v.to(_model_dtype)

                gen_kwargs = dict(
                    use_audio_in_video=attempt_audio,
                    return_audio=False,
                    max_new_tokens=max_new,
                )
                if do_sample:
                    gen_kwargs.update(dict(
                        do_sample=True,
                        temperature=temperature,
                        top_p=top_p,
                    ))
                else:
                    gen_kwargs["do_sample"] = False

                with torch.no_grad():
                    generated_ids = model.generate(**inputs, **gen_kwargs)

                trimmed = [
                    out[len(inp):]
                    for inp, out in zip(inputs.input_ids, generated_ids)
                ]
                caption = processor.batch_decode(
                    trimmed,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )[0].strip()
                err = None
                break  # success
            except Exception as e:
                import traceback as _tb  # noqa: PLC0415
                tb = _tb.format_exc()
                err = f"{type(e).__name__}: {e}"
                # Trim the giant 'data=...' blob from Qwen2_5OmniProcessor
                # errors so logs stay readable.
                if len(err) > 500:
                    err = err[:500] + "...<truncated>"
                print(
                    f"[GPU {gpu_id}] task {t_idx} attempt audio={attempt_audio} "
                    f"failed: {err}\n{tb[-1500:]}",
                    flush=True,
                )
                # CUDA OOM: free cache and continue (this attempt's failure
                # propagates to the next attempt or is recorded below).
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

        if err is not None and not caption:
            with error_counter.get_lock():
                error_counter.value += 1
            rec = {
                "idx": t_idx,
                "output": None,
                "error": err,
                "error_traceback": tb[-16000:] if err is not None else None,
            }
        else:
            rec = {"idx": t_idx, "output": caption}
            if err is not None:
                # Recorded as fallback success but keep the original audio
                # error for transparency.
                rec["audio_fallback_error"] = err
                rec["audio_fallback_traceback"] = tb[-16000:]

        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out_f.flush()

        with counter.get_lock():
            counter.value += 1

    out_f.close()
    elapsed = time.time() - t_start
    print(
        f"[GPU {gpu_id}] done {len(tasks)} tasks in {elapsed:.1f}s "
        f"({len(tasks)/max(elapsed, 1e-3):.2f} req/s)",
        flush=True,
    )


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

def _load_inputs(jsonl_path: str) -> list[dict]:
    tasks = []
    with open(jsonl_path) as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            task = {
                "idx": i,
                "video_path": rec["video_path"],
                "user_text": rec["prompt"],
                "max_new_tokens": rec.get("max_new_tokens", 2048),
                "_orig_id": rec["id"],
                "_benchmark": rec.get("benchmark", ""),
            }
            tasks.append(task)
    return tasks


def _chunk_tasks(tasks: list[dict], n_gpus: int) -> list[list[dict]]:
    chunks: list[list[dict]] = [[] for _ in range(n_gpus)]
    for i, task in enumerate(tasks):
        chunks[i % n_gpus].append(task)
    return chunks


def _emit_merged(
    f,
    orig_records: dict[int, dict],
    n_tasks: int,
    rmap: dict[int, dict],
    error_f=None,
) -> tuple[int, int]:
    """Write final-schema records by merging orig input with worker results.

    Returns (ok_count, err_count). If error_f is given, also appends failed
    samples (with traceback) to it.
    """
    ok = err = 0
    for idx in range(n_tasks):
        orig = orig_records[idx]
        gen = rmap.get(idx, {"output": None, "error": "worker_missing"})
        merged = {
            "id": orig["id"],
            "benchmark": orig.get("benchmark", ""),
            "video_path": orig["video_path"],
            "model_output": gen.get("output"),
            "meta": orig.get("meta", {}),
        }
        if gen.get("error"):
            merged["error"] = gen["error"]
            err += 1
        else:
            ok += 1
        if gen.get("audio_fallback_error"):
            merged["audio_fallback_error"] = gen["audio_fallback_error"]
        if gen.get("error_traceback"):
            merged["error_traceback"] = gen["error_traceback"]
        if gen.get("audio_fallback_traceback"):
            merged["audio_fallback_traceback"] = gen["audio_fallback_traceback"]
        f.write(json.dumps(merged, ensure_ascii=False) + "\n")

        if error_f and (
            gen.get("error")
            or gen.get("audio_fallback_error")
            or gen.get("error_traceback")
        ):
            error_rec = {
                "id": merged["id"],
                "benchmark": merged["benchmark"],
                "video_path": merged["video_path"],
                "error": gen.get("error"),
                "error_traceback": gen.get("error_traceback"),
                "audio_fallback_error": gen.get("audio_fallback_error"),
                "audio_fallback_traceback": gen.get("audio_fallback_traceback"),
            }
            error_f.write(json.dumps(error_rec, ensure_ascii=False) + "\n")
    return ok, err


def main() -> None:
    parser = argparse.ArgumentParser(
        description="HF-backend inference for prepared eval JSONLs",
    )
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument(
        "--model", type=str,
        default="Qwen/Qwen2.5-Omni-7B",
    )
    parser.add_argument("--lora", type=str, default=None)
    parser.add_argument("--num-gpus", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--use-audio", type=int, default=1)
    parser.add_argument("--fps", type=float, default=None,
                        help="Override fps (None: rely on env / qwen-vl-utils default)")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Per-clip max frames. None: rely on FPS_MAX_FRAMES env.")
    parser.add_argument("--max-pixels", type=int, default=None,
                        help="Per-frame max pixels. None: rely on VIDEO_MAX_PIXELS env.")
    parser.add_argument("--do-sample", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--audio-fallback", type=int, default=0,
        help="DEPRECATED: kept for CLI compatibility. Strict audio policy is "
             "now the default (no silent fallback to use_audio_in_video=False). "
             "Set to 1 only for diagnostic runs on legacy data.",
    )
    parser.add_argument(
        "--multiseed", action="store_true",
        help="Replicate the full input to every GPU, each running the complete "
             "dataset with a different seed (seed = --seed + gpu_id). Produces "
             "one complete output file per seed in <output>.multiseed/ instead "
             "of sharding/merging. Use for ensembling/selection across seeds.",
    )
    # Accept (and ignore) vllm-only args so we can be a drop-in replacement
    # for run_inference.py in scripts/eval.sh.
    parser.add_argument("--max-model-len", type=int, default=None,
                        help=argparse.SUPPRESS)
    parser.add_argument("--max-num-seqs", type=int, default=None,
                        help=argparse.SUPPRESS)
    parser.add_argument("--gpu-mem", type=float, default=None,
                        help=argparse.SUPPRESS)
    parser.add_argument("--lora-rank", type=int, default=None,
                        help=argparse.SUPPRESS)
    parser.add_argument("--prep-threads", type=int, default=None,
                        help=argparse.SUPPRESS)
    parser.add_argument(
        "--error-output", type=str, default=None,
        help="Append/write failed samples (with traceback) to this JSONL",
    )
    parser.add_argument(
        "--error-append", action="store_true",
        help="Append to --error-output instead of overwriting",
    )
    parser.add_argument(
        "--log-dir", type=str, default=None,
        help="Per-GPU worker log directory (default: log/infer_<input_stem>_hf)",
    )
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"ERROR: input not found: {args.input}")
        sys.exit(1)

    tasks = _load_inputs(args.input)
    if not tasks:
        print("ERROR: no tasks loaded from input JSONL")
        sys.exit(1)

    for t in tasks:
        t["max_new_tokens"] = args.max_new_tokens

    orig_records: dict[int, dict] = {}
    with open(args.input) as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            orig_records[i] = json.loads(line)

    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if visible:
        gpu_ids = [int(g) for g in visible.split(",") if g.strip()]
    else:
        gpu_ids = list(range(args.num_gpus))
    n_gpus = min(args.num_gpus, len(gpu_ids), len(tasks))
    gpu_ids = gpu_ids[:n_gpus]

    if args.multiseed:
        chunks = [list(tasks) for _ in range(n_gpus)]
        print(f"[hf-infer] MULTISEED: each of {n_gpus} GPUs runs all "
              f"{len(tasks)} videos, seed = {args.seed}+gpu_id")
    else:
        chunks = _chunk_tasks(tasks, n_gpus)

    print(f"[hf-infer] {len(tasks)} videos | {n_gpus} GPUs {gpu_ids}")
    print(f"  Model: {args.model}")
    print(f"  LoRA:  {args.lora or 'none'}")
    print(f"  Audio: {'on' if args.use_audio else 'off'}"
          f" (fallback={'on' if args.audio_fallback else 'off'})")
    print()

    bench_name = os.path.splitext(os.path.basename(args.input))[0]
    log_dir = args.log_dir or os.path.join("log", f"infer_{bench_name}_hf")
    os.makedirs(log_dir, exist_ok=True)
    tmp_dir = tempfile.mkdtemp(prefix="eval_infer_hf_", dir=log_dir)

    ctx = mp.get_context("spawn")
    counter = ctx.Value("i", 0)
    error_counter = ctx.Value("i", 0)

    procs: list = []
    out_paths: list[str] = []
    for i, gpu_id in enumerate(gpu_ids):
        chunk = chunks[i]
        if not chunk:
            continue
        out_path = os.path.join(tmp_dir, f"gpu_{gpu_id}.jsonl")
        log_path = os.path.join(log_dir, f"gpu_{gpu_id}.log")
        out_paths.append(out_path)
        worker_seed = args.seed + gpu_id if args.multiseed else args.seed

        p = ctx.Process(
            target=_worker,
            kwargs=dict(
                gpu_id=gpu_id,
                ckpt=args.model,
                lora_path=args.lora,
                tasks=chunk,
                use_audio=bool(args.use_audio),
                fps=args.fps,
                max_frames=args.max_frames,
                max_pixels=args.max_pixels,
                max_new_tokens=args.max_new_tokens,
                do_sample=bool(args.do_sample),
                temperature=args.temperature,
                top_p=args.top_p,
                seed=worker_seed,
                audio_fallback=bool(args.audio_fallback),
                out_path=out_path,
                log_path=log_path,
                counter=counter,
                error_counter=error_counter,
            ),
        )
        p.start()
        procs.append(p)

    from tqdm.auto import tqdm  # noqa: PLC0415
    total = len(tasks)
    with tqdm(total=total, desc="HF Inference", unit="video") as bar:
        last = 0
        while any(p.is_alive() for p in procs):
            time.sleep(2)
            cur = counter.value
            bar.update(cur - last)
            bar.set_postfix(errors=error_counter.value)
            last = cur
        cur = counter.value
        bar.update(cur - last)

    for p in procs:
        p.join()

    failed_gpus = [
        gpu_ids[i] for i, p in enumerate(procs) if p.exitcode not in (0, None)
    ]
    if failed_gpus:
        print(f"\nWARNING: workers on GPUs {failed_gpus} failed. Check logs in {log_dir}/")

    # Build per-GPU result maps (keyed by output position).
    per_gpu_results: list[dict[int, dict]] = [{} for _ in out_paths]
    for i, out_path in enumerate(out_paths):
        if not os.path.exists(out_path):
            continue
        with open(out_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                per_gpu_results[i][rec["idx"]] = rec

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    if args.multiseed:
        # One complete merged file per seed; no single-file aggregation.
        ms_dir = args.output + ".multiseed"
        os.makedirs(ms_dir, exist_ok=True)
        print(f"\nMultiseed: writing {n_gpus} complete outputs to {ms_dir}/")
        total_ok = total_err = 0
        for i, gpu_id in enumerate(gpu_ids):
            seed_i = args.seed + gpu_id
            seed_out = os.path.join(ms_dir, f"seed{seed_i}.jsonl")
            with open(seed_out, "w", encoding="utf-8") as f:
                ok, err = _emit_merged(
                    f, orig_records, len(tasks), per_gpu_results[i],
                )
            total_ok += ok
            total_err += err
            print(f"  seed{seed_i}: {ok} ok, {err} errors -> {seed_out}")
        print(f"\nMultiseed done: {total_ok} ok, {total_err} errors "
              f"across {n_gpus} seeds -> {ms_dir}/")
        print(f"Worker logs: {log_dir}")
        return

    # Default: merge all GPUs into one output file (last-writer wins, but
    # chunks are disjoint so there is no collision).
    results: dict[int, dict] = {}
    for rmap in per_gpu_results:
        results.update(rmap)

    ok_count = 0
    err_count = 0
    error_f = None
    if args.error_output:
        os.makedirs(os.path.dirname(args.error_output) or ".", exist_ok=True)
        err_mode = "a" if args.error_append else "w"
        error_f = open(args.error_output, err_mode, encoding="utf-8")

    with open(args.output, "w", encoding="utf-8") as f:
        ok_count, err_count = _emit_merged(
            f, orig_records, len(tasks), results, error_f,
        )

    if error_f is not None:
        error_f.close()

    print(f"\nDone: {ok_count} ok, {err_count} errors -> {args.output}")
    if args.error_output:
        print(f"Errors log: {args.error_output}")
    print(f"Worker logs: {log_dir}")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
