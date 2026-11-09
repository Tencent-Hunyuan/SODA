#!/usr/bin/env python3
"""Run vLLM DP inference on prepared eval JSONL files.

Reads an eval input JSONL (from prepare_eval_inputs.py), distributes across
GPUs via the existing vllm_dp_backend worker, collects results.

Usage:
    python -m soda.eval.run_inference \\
        --input  outputs/eval/argus_input.jsonl \\
        --output outputs/eval/argus_output.jsonl \\
        --model  /path/to/Qwen2_5-Omni-7B \\
        --num-gpus 8

Or via scripts/eval.sh for all benchmarks at once.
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

from tqdm.auto import tqdm

logger = logging.getLogger(__name__)

# The worker function lives in vllm_dp_backend; we import it lazily to
# avoid torch CUDA init in the parent.


def _load_inputs(jsonl_path: str) -> list[dict]:
    """Load eval JSONL and convert to vLLM DP worker task format."""
    tasks = []
    with open(jsonl_path) as f:
        for i, line in enumerate(f):
            rec = json.loads(line)
            task = {
                "idx": i,
                "video_path": rec["video_path"],
                "user_text": rec["prompt"],
                "max_new_tokens": rec.get("max_new_tokens", 2048),
                "min_new_tokens": rec.get("min_new_tokens", 10),
                "do_sample": False,
                "temperature": 0.0,
                "n_samples": 1,
                "_orig_id": rec["id"],
                "_benchmark": rec.get("benchmark", ""),
            }
            tasks.append(task)
    return tasks


def _chunk_tasks(tasks: list[dict], n_gpus: int) -> list[list[dict]]:
    """Round-robin split tasks across GPUs."""
    chunks: list[list[dict]] = [[] for _ in range(n_gpus)]
    for i, task in enumerate(tasks):
        chunks[i % n_gpus].append(task)
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark inference via vLLM DP")
    parser.add_argument("--input", type=str, required=True, help="Eval input JSONL")
    parser.add_argument("--output", type=str, required=True, help="Output JSONL path")
    parser.add_argument(
        "--model", type=str,
        default="Qwen/Qwen2.5-Omni-7B",
    )
    parser.add_argument("--lora", type=str, default=None, help="Optional LoRA adapter path")
    parser.add_argument("--num-gpus", type=int, default=8)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--gpu-mem", type=float, default=0.85)
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--prep-threads", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--use-audio", type=int, default=1)
    parser.add_argument("--audio-sample-rate", type=int, default=16000)
    parser.add_argument("--audio-max-seconds", type=float, default=120.0)
    parser.add_argument("--audio-silence-sec", type=float, default=1.0)
    parser.add_argument(
        "--audio-fallback", type=int, default=1,
        help="If 1, fall back to video-only when audio decode fails (default: 1)",
    )
    args = parser.parse_args()

    # Load input records
    input_path = args.input
    if not os.path.exists(input_path):
        print(f"ERROR: input not found: {input_path}")
        sys.exit(1)

    tasks = _load_inputs(input_path)
    if not tasks:
        print("ERROR: no tasks loaded from input JSONL")
        sys.exit(1)

    # Override max_new_tokens from CLI
    for t in tasks:
        t["max_new_tokens"] = args.max_new_tokens

    # Also load the original records for join later
    orig_records = {}
    with open(input_path) as f:
        for i, line in enumerate(f):
            orig_records[i] = json.loads(line)

    n_gpus = min(args.num_gpus, len(tasks))
    chunks = _chunk_tasks(tasks, n_gpus)

    print(f"Inference: {len(tasks)} videos on {n_gpus} GPUs")
    print(f"  Model: {args.model}")
    print(f"  LoRA:  {args.lora or 'none'}")
    print(f"  Audio: {'on' if args.use_audio else 'off'}")
    print()

    # Worker temp outputs + logs under OPD/log/
    bench_name = os.path.splitext(os.path.basename(args.input))[0]
    log_dir = os.path.join("log", f"infer_{bench_name}")
    os.makedirs(log_dir, exist_ok=True)
    tmp_dir = tempfile.mkdtemp(prefix="eval_infer_", dir=log_dir)

    # Shared counters
    counter = mp.Value("i", 0)
    prep_counter = mp.Value("i", 0)
    error_counter = mp.Value("i", 0)

    # Import worker function
    from soda.vllm_dp_backend import _worker  # noqa: PLC0415

    # Spawn workers
    processes = []
    out_paths = []
    for gpu_id in range(n_gpus):
        out_path = os.path.join(tmp_dir, f"gpu_{gpu_id}.jsonl")
        log_path = os.path.join(log_dir, f"gpu_{gpu_id}.log")
        out_paths.append(out_path)

        p = mp.Process(
            target=_worker,
            kwargs=dict(
                gpu_id=gpu_id,
                ckpt=args.model,
                lora_path=args.lora,
                use_audio=bool(args.use_audio),
                audio_sr=args.audio_sample_rate,
                audio_max_sec=args.audio_max_seconds,
                audio_silence_sec=args.audio_silence_sec,
                max_model_len=args.max_model_len,
                max_num_seqs=args.max_num_seqs,
                gpu_mem=args.gpu_mem,
                lora_rank=args.lora_rank,
                prep_threads=args.prep_threads,
                tasks=chunks[gpu_id],
                out_path=out_path,
                log_path=log_path,
                counter=counter,
                prep_counter=prep_counter,
                error_counter=error_counter,
                audio_fallback=bool(args.audio_fallback),
            ),
        )
        p.start()
        processes.append(p)

    # Progress bar
    total = len(tasks)
    with tqdm(total=total, desc="Inference", unit="video") as bar:
        last = 0
        while any(p.is_alive() for p in processes):
            time.sleep(2)
            cur = counter.value
            bar.update(cur - last)
            bar.set_postfix(errors=error_counter.value)
            last = cur
        cur = counter.value
        bar.update(cur - last)

    # Wait for all
    for p in processes:
        p.join()

    failed_gpus = [i for i, p in enumerate(processes) if p.exitcode != 0]
    if failed_gpus:
        print(f"\nWARNING: workers on GPUs {failed_gpus} failed. Check logs:")
        for g in failed_gpus:
            print(f"  {log_dir}/gpu_{g}.log")

    # Aggregate results
    results: dict[int, dict] = {}
    for out_path in out_paths:
        if not os.path.exists(out_path):
            continue
        with open(out_path) as f:
            for line in f:
                rec = json.loads(line)
                results[rec["idx"]] = rec

    # Merge with original input and write output
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    ok_count = 0
    err_count = 0
    with open(args.output, "w") as f:
        for idx in range(len(tasks)):
            orig = orig_records[idx]
            gen = results.get(idx, {"output": None, "error": "worker_missing"})
            merged = {
                "id": orig["id"],
                "benchmark": orig.get("benchmark", ""),
                "video_path": orig["video_path"],
                "model_output": gen.get("output"),
                "meta": orig.get("meta", {}),
            }
            if gen.get("error"):
                merged["error"] = gen["error"]
                err_count += 1
            else:
                ok_count += 1
            f.write(json.dumps(merged, ensure_ascii=False) + "\n")

    print(f"\nDone: {ok_count} ok, {err_count} errors → {args.output}")
    print(f"Worker logs: {log_dir}")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
