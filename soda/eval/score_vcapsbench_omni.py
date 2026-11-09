#!/usr/bin/env python3
"""Score VCapsBench-Omni: evaluate captions via 3-modality binary QA.

Extends the original VCapsBench evaluation to three modalities:
  - Visual QA: scene understanding, object detection, action recognition, etc.
  - Audio QA: speech, music, sound effects, ambience, etc.
  - AV-Joint QA: audio-visual correspondence, sync, cross-modal reasoning

Pipeline:
  1. For each video, take the model caption + binary QA pairs (all three modalities)
  2. Ask an LLM judge: given the caption, is the answer to each QA "Yes"/"No"?
  3. Compare with GT answer → compute AR, IR, CR per modality/dimension and overall

Metrics:
  - AR (Accuracy Rate):       correct / total
  - IR (Inconsistency Rate):  incorrect / (total - unanswerable)
  - CR (Coverage Rate):       1 - unanswerable / total

The paper uses Gemini 2.5 Pro as the judge. Any OpenAI-compatible endpoint
works; configure it via JUDGE_BASE_URL / JUDGE_API_KEY (see
``soda/eval/judge.py``).

Usage:
    python -m soda.eval.score_vcapsbench_omni \\
        --input outputs/eval/vcapsbench_omni_output.jsonl \\
        --output outputs/eval/vcapsbench_omni_scores.json \\
        --judge gemini-2.5-pro
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from tqdm.auto import tqdm

from soda.eval.judge import auth_headers, chat_completions_url, extra_body, require_api_key

# ---------------------------------------------------------------------------
# VCapsBench QA evaluation prompt — matching official LLM4eval-m.py
# ---------------------------------------------------------------------------

EVAL_PROMPT = """\
You are good at TextQA, capable of answering user questions based on provided textual content. The user will supply a piece of text, which is a caption describing the content of a video or image. Your task is to answer the user's question based on this caption. Please respond using the following format:
Answer@@@Detailed Analysis

Format Analysis:
Answer: Indicate whether the answer to the user's question is "Yes" "No" or "Unanswerable",
Detailed Analysis: Provide a detailed analysis supporting your conclusion.
If the caption does not contain enough information to answer the user's question, respond with "Unanswerable" and provide an explanation for your inability to answer.

Example:
Caption: "A group of people are playing soccer in a park on a sunny day."
User's Question: "Is it raining in the video?"
Response must:
No@@@The caption describes the scene as taking place on a sunny day, which implies that it is not raining.

Your Task:
The caption for the video/image is as follows: "{caption}"
The user's question is: "{question}"

Please ensure that your response adheres to the structured format provided, as "Answer@@@Detailed Analysis" (The answer can only be one of "Yes", "No" or "Unanswerable"). Don't use any prefixes, just answer directly."""


# ---------------------------------------------------------------------------
# LLM judge (OpenAI-compatible)
# ---------------------------------------------------------------------------

def _call_judge(
    prompt: str,
    model: str,
    max_retries: int = 3,
    timeout: int = 120,
) -> str:
    """Call the judge model via an OpenAI-compatible API."""
    url = chat_completions_url()
    headers = auth_headers()
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "temperature": 0.0,
        "max_tokens": 8192,
    }
    body.update(extra_body())

    last_error = "ERROR: max retries exceeded"
    for attempt in range(max_retries):
        try:
            resp = requests.post(url, headers=headers, json=body, timeout=timeout)
            if resp.status_code == 200:
                data = resp.json()
                if data.get("choices"):
                    msg = data["choices"][0].get("message", {})
                    return (msg.get("content") or "").strip()
                return f"RAW_RESPONSE: {json.dumps(data, ensure_ascii=False)}"
            elif resp.status_code == 429:
                last_error = f"ERROR: HTTP 429 | body: {resp.text[:500]}"
                time.sleep(2 ** attempt + 1)
                continue
            else:
                if attempt < max_retries - 1:
                    time.sleep(1)
                    continue
                return f"ERROR: HTTP {resp.status_code} | body: {resp.text[:500]}"
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(1)
                continue
            return f"ERROR: {e}"

    return last_error


# ---------------------------------------------------------------------------
# Scoring logic
# ---------------------------------------------------------------------------

def _parse_qa_string(qa_str: str) -> tuple[str, str, str]:
    """Parse QA string: 'dimension*question*answer'."""
    parts = qa_str.split("*")
    if len(parts) >= 3:
        return parts[0], parts[1], parts[2].lower()
    return "", "", ""


def _classify_modality(dimension: str) -> str:
    """Classify dimension string into modality: visual / audio / av_joint."""
    dim_lower = dimension.lower()
    if dim_lower.startswith("audio."):
        return "audio"
    elif dim_lower.startswith("avjoint."):
        return "av_joint"
    else:
        return "visual"


def _parse_judge_response(raw: str) -> str:
    """Parse the judge's raw response to extract yes/no/unanswerable."""
    if not raw:
        return "error_empty"

    # Check for error markers
    if raw.startswith("ERROR:") or raw.startswith("RAW_RESPONSE:"):
        return "error_api"

    # Try to extract answer from "Answer@@@Analysis" format
    if "@@@" in raw:
        pred = raw.split("@@@")[0].strip().lower()
    else:
        # Sometimes the model just says Yes/No directly
        pred = raw.strip().lower()

    # Normalize
    if pred in ("yes", "yes.", '"yes"'):
        return "yes"
    elif pred in ("no", "no.", '"no"'):
        return "no"
    elif "unanswerable" in pred:
        return "unanswerable"
    elif pred.startswith("yes"):
        return "yes"
    elif pred.startswith("no"):
        return "no"
    else:
        return f"unparsed:{pred[:50]}"


def score_one_qa(
    video_id: str,
    model_caption: str,
    qa_str: str,
    model_marker: str,
    details_file: str | None = None,
) -> dict | None:
    """Score one QA pair against a caption. Appends the record to details_file."""
    dim, question, gt_answer = _parse_qa_string(qa_str)
    if not question or not gt_answer:
        return None

    modality = _classify_modality(dim)
    prompt = EVAL_PROMPT.format(caption=model_caption, question=question)

    try:
        raw_response = _call_judge(prompt, model_marker)
    except Exception as e:
        raw_response = f"ERROR: exception {e}"

    pred_answer = _parse_judge_response(raw_response)

    if pred_answer in ("yes", "no"):
        correct = int(gt_answer == pred_answer)
        answerable = True
        status = "scored"
    elif pred_answer == "unanswerable":
        correct = 0
        answerable = False
        status = "scored"
    else:
        correct = 0
        answerable = False
        status = "failed"

    record = {
        "video_id": video_id,
        "modality": modality,
        "dimension": dim,
        "question": question,
        "gt_answer": gt_answer,
        "pred_answer": pred_answer,
        "raw_response": raw_response[:2000],  # keep more for debugging
        "correct": correct,
        "answerable": answerable,
        "status": status,
    }
    if details_file:
        _write_detail(details_file, record)
    return record


def score_one_video(
    video_id: str,
    model_caption: str,
    qa_list: list[str],
    model_marker: str,
    details_file: str | None = None,
) -> list[dict]:
    """Score one video's caption against its QA pairs. Returns per-QA results."""
    results = []
    for qa_str in qa_list:
        record = score_one_qa(video_id, model_caption, qa_str, model_marker, details_file)
        if record is not None:
            results.append(record)
    return results


# Thread-safe file writer
_write_lock = __import__("threading").Lock()


def _write_detail(filepath: str, record: dict) -> None:
    """Append one record to the details JSONL file (thread-safe)."""
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with _write_lock:
        with open(filepath, "a") as f:
            f.write(line)


def _compute_metrics(qa_results: list[dict]) -> dict:
    # Only count successfully scored items
    scored = [r for r in qa_results if r["status"] == "scored"]
    total = len(scored)
    if total == 0:
        return {"AR": 0, "IR": 0, "CR": 0, "n": 0, "n_failed": len(qa_results) - len(scored)}
    correct = sum(r["correct"] for r in scored)
    answerable = sum(1 for r in scored if r["answerable"])
    unanswerable = total - answerable
    incorrect = answerable - correct

    ar = correct / total
    ir = incorrect / answerable if answerable > 0 else 0
    cr = 1 - unanswerable / total

    return {
        "AR": round(ar, 4),
        "IR": round(ir, 4),
        "CR": round(cr, 4),
        "n": total,
        "n_failed": len(qa_results) - len(scored),
        "correct": correct,
        "incorrect": incorrect,
        "unanswerable": unanswerable,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score VCapsBench-Omni")
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--judge", type=str, default="gemini-2.5-pro",
                        help="Judge model name passed to the OpenAI-compatible API")
    parser.add_argument("--max-workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None, help="Limit videos")
    parser.add_argument("--qa-limit", type=int, default=None, help="Limit QAs per video")
    parser.add_argument("--resume", action="store_true",
                        help="Keep QAs already scored in the details file and only judge the rest")
    args = parser.parse_args()

    require_api_key()

    model_marker = args.judge
    print(f"Judge: {model_marker} @ {chat_completions_url()}")

    records = []
    with open(args.input) as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("model_output") and rec.get("meta", {}).get("qa"):
                records.append(rec)
    if args.limit:
        records = records[: args.limit]

    total_qas = sum(len(r["meta"]["qa"]) for r in records)
    print(f"VCapsBench-Omni: {len(records)} videos, {total_qas} QA pairs")

    # --- Prepare details file (stream-write each QA result immediately) ---
    output_path = Path(args.output)
    details_path = str(output_path.with_name(output_path.stem + "_details.jsonl"))
    def _key(video_id, dim, question, gt):
        return (video_id, dim, question, gt)

    all_results = []
    done = set()
    if args.resume and os.path.exists(details_path):
        with open(details_path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r["status"] == "scored":
                    k = _key(r["video_id"], r["dimension"], r["question"], r["gt_answer"])
                    if k not in done:
                        done.add(k)
                        all_results.append(r)
        print(f"Resuming: {len(all_results)} QAs already scored")
    with open(details_path, "w") as f:
        for r in all_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Streaming details to: {details_path}")

    # --- Run scoring (one task per QA) ---
    tasks = []
    for rec in records:
        qa_list = rec["meta"]["qa"]
        if args.qa_limit:
            qa_list = qa_list[: args.qa_limit]
        for qa_str in qa_list:
            dim, question, gt = _parse_qa_string(qa_str)
            if _key(rec["id"], dim, question, gt) not in done:
                tasks.append((rec["id"], rec["model_output"], qa_str))
    print(f"{len(tasks)} QAs to judge")

    error_samples_printed = 0
    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futures = [pool.submit(score_one_qa, vid, cap, qa, model_marker, details_path)
                   for vid, cap, qa in tasks]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Scoring"):
            try:
                r = fut.result()
            except Exception as e:
                print(f"  ERROR: {e}")
                continue
            if r is None:
                continue
            all_results.append(r)
            if r["status"] == "failed" and error_samples_printed < 5:
                print(f"\n  [DEBUG] Failed QA — video={r['video_id']}")
                print(f"    question: {r['question'][:80]}")
                print(f"    raw_response: {r['raw_response'][:200]}")
                error_samples_printed += 1

    print(f"\nDetails saved: {details_path} ({len(all_results)} records)")

    # --- Compute metrics ---
    n_scored = sum(1 for r in all_results if r["status"] == "scored")
    n_failed = sum(1 for r in all_results if r["status"] == "failed")
    print(f"Scored: {n_scored}, Failed: {n_failed}, Total: {len(all_results)}")

    overall = _compute_metrics(all_results)

    # Per-modality
    by_modality = defaultdict(list)
    for r in all_results:
        by_modality[r["modality"]].append(r)
    modality_metrics = {mod: _compute_metrics(rs) for mod, rs in sorted(by_modality.items())}

    # Per-dimension (fine-grained)
    by_dim = defaultdict(list)
    for r in all_results:
        by_dim[r["dimension"]].append(r)
    dim_metrics = {dim: _compute_metrics(rs) for dim, rs in sorted(by_dim.items())}

    summary = {
        "benchmark": "VCapsBench-Omni",
        "judge_model": args.judge,
        "model_marker": model_marker,
        "n_videos": len(records),
        "n_qa_total": len(all_results),
        "n_qa_scored": n_scored,
        "n_qa_failed": n_failed,
        "overall": overall,
        "per_modality": modality_metrics,
        "per_dimension": dim_metrics,
    }

    with open(args.output, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"VCapsBench-Omni Results ({len(records)} videos, {n_scored} scored, {n_failed} failed)")
    print(f"  Overall:   AR={overall['AR']:.2%}  IR={overall['IR']:.2%}  CR={overall['CR']:.2%}")
    print()
    print("  Per-modality:")
    for mod, m in modality_metrics.items():
        print(f"    {mod:12s}: AR={m['AR']:.2%}  IR={m['IR']:.2%}  CR={m['CR']:.2%}  (n={m['n']}, failed={m['n_failed']})")
    print()
    print("  Per-dimension (top-level):")
    for dim, m in dim_metrics.items():
        print(f"    {dim:30s}: AR={m['AR']:.2%}  IR={m['IR']:.2%}  CR={m['CR']:.2%}  (n={m['n']})")
    print(f"{'='*60}")
    print(f"Scores:  {args.output}")
    print(f"Details: {details_path}")


if __name__ == "__main__":
    main()
