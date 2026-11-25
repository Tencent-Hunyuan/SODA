#!/usr/bin/env python3
"""Score UGC-VideoCap: evaluate captions via multi-dimension QA judge.

Pipeline (follows the official UGC-VideoCap eval_caption.py):
  1. For each video, take the model caption + GT QA pairs from multiple dimensions
  2. Ask an LLM judge to score (1-10) how well the caption covers the GT answer
  3. Aggregate scores into: visual, audio, details, and overall average

Dimensions:
  - visual:  back_ground_change_new, object
  - audio:   tone, voice_source
  - details: final_caption_qa, ocr

Usage:
    python -m soda.eval.score_ugc_videocap \\
        --input outputs/eval/ugc_videocap_output.jsonl \\
        --output outputs/eval/ugc_videocap_scores.json \\
        --judge gemini-2.5-pro

The judge endpoint is configured via JUDGE_BASE_URL / JUDGE_API_KEY
(see ``soda/eval/judge.py``).
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from tqdm.auto import tqdm

from soda.eval.judge import auth_headers, chat_completions_url, extra_body, require_api_key

# ---------------------------------------------------------------------------
# Dimension → category mapping
# ---------------------------------------------------------------------------

DIMENSION_CATEGORY = {
    "back_ground_change_new": "visual",
    "object": "visual",
    "tone": "audio",
    "voice_source": "audio",
    "final_caption_qa": "details",
    "ocr": "details",
}

# ---------------------------------------------------------------------------
# LLM Judge prompt
# ---------------------------------------------------------------------------

JUDGE_PROMPT = """\
You are an expert evaluator for video captioning quality. You will be given:
1. A model-generated caption describing a video.
2. A ground-truth question and answer about the video.

Your task: Evaluate how well the model caption covers the information in the ground-truth answer.

Score from 1 to 10:
- 10: The caption perfectly captures all details in the ground-truth answer.
- 7-9: The caption covers most key information with minor omissions.
- 4-6: The caption partially covers the information.
- 1-3: The caption barely or does not cover the information.

Model Caption:
"{caption}"

Question: {question}
Ground-Truth Answer: {gt_answer}

Respond with ONLY a single integer score (1-10), nothing else."""

JUDGE_PROMPT_MCQ = """\
You are an expert evaluator for video understanding. You will be given:
1. A model-generated caption describing a video.
2. A multiple-choice question about the video with the correct answer.

Your task: Based on the model caption, determine if the caption contains enough information to correctly answer the question.

Score from 1 to 10:
- 10: The caption clearly and unambiguously supports the correct answer.
- 7-9: The caption mostly supports the correct answer with some ambiguity.
- 4-6: The caption partially supports the correct answer.
- 1-3: The caption does not support or contradicts the correct answer.

Model Caption:
"{caption}"

Question: {question}
Options: {options}
Correct Answer: {gt_answer}

Respond with ONLY a single integer score (1-10), nothing else."""

JUDGE_PROMPT_OCR = """\
You are an expert evaluator for video captioning quality. You will be given:
1. A model-generated caption describing a video.
2. A list of on-screen text (OCR) that appears in the video.

Your task: Evaluate how well the model caption captures the on-screen text content.

Score from 1 to 10:
- 10: The caption mentions all or nearly all of the on-screen text accurately.
- 7-9: The caption mentions most of the key on-screen text.
- 4-6: The caption mentions some of the on-screen text.
- 1-3: The caption barely or does not mention the on-screen text.

Model Caption:
"{caption}"

On-screen text (OCR ground-truth):
{ocr_text}

Respond with ONLY a single integer score (1-10), nothing else."""


def _call_llm(prompt: str, model: str = "gemini-2.5-pro",
              max_tokens: int = 2048, max_retries: int = 3, timeout: int = 120) -> str:
    """Call the LLM judge via an OpenAI-compatible API."""
    url = chat_completions_url()
    headers = auth_headers()
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    body.update(extra_body())

    for attempt in range(max_retries):
        try:
            resp = requests.post(url, headers=headers, json=body, timeout=timeout)
            if resp.status_code == 200:
                data = resp.json()
                if data.get("choices"):
                    msg = data["choices"][0].get("message", {})
                    return msg.get("content", "").strip()
                return ""
            elif resp.status_code == 429:
                time.sleep(2 ** attempt + 1)
                continue
            else:
                if attempt < max_retries - 1:
                    time.sleep(1)
                    continue
                return ""
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(1)
                continue
            return ""

    return ""


def _parse_score(raw: str) -> float | None:
    """Extract integer score from judge response."""
    raw = raw.strip()
    # Try to parse first token as number
    for token in raw.split():
        try:
            score = int(token)
            if 1 <= score <= 10:
                return float(score)
        except ValueError:
            continue
    return None


def score_one_item(
    video_id: str,
    model_caption: str,
    dimension: str,
    question: str,
    gt_answer: str,
    options: list[str] | None,
    judge_model: str,
) -> dict | None:
    """Score one QA item for a video."""
    if dimension == "ocr":
        # OCR: gt_answer is a list of strings joined
        prompt = JUDGE_PROMPT_OCR.format(
            caption=model_caption,
            ocr_text=gt_answer,
        )
    elif options:
        # MCQ (tone, voice_source)
        prompt = JUDGE_PROMPT_MCQ.format(
            caption=model_caption,
            question=question,
            options=", ".join(options),
            gt_answer=gt_answer,
        )
    else:
        # Open-ended QA
        prompt = JUDGE_PROMPT.format(
            caption=model_caption,
            question=question,
            gt_answer=gt_answer,
        )

    try:
        raw = _call_llm(prompt, model=judge_model)
        score = _parse_score(raw)
    except Exception:
        score = None

    if score is None:
        return None

    return {
        "video_id": video_id,
        "dimension": dimension,
        "category": DIMENSION_CATEGORY.get(dimension, "other"),
        "score": score,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score UGC-VideoCap")
    parser.add_argument("--input", type=str, required=True,
                        help="Model output JSONL from inference")
    parser.add_argument("--data-dir", type=str,
                        default="data/benchmarks/UGC-VideoCap",
                        help="UGC-VideoCap benchmark data directory")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--judge", type=str, default="gemini-2.5-pro")
    parser.add_argument("--max-workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit number of videos to score")
    args = parser.parse_args()

    require_api_key()

    data_dir = Path(args.data_dir)

    # Load model outputs (video_id → caption)
    captions = {}
    with open(args.input) as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("model_output"):
                captions[rec["id"]] = rec["model_output"]

    if args.limit:
        video_ids = list(captions.keys())[:args.limit]
        captions = {k: captions[k] for k in video_ids}

    print(f"UGC-VideoCap: {len(captions)} videos with captions, judge={args.judge}")

    # Load QA data for each dimension
    qa_items = []  # list of (video_id, dimension, question, gt_answer, options)

    # 1) final_caption_qa.json — open-ended
    caption_qa_file = data_dir / "final_caption_qa.json"
    if caption_qa_file.exists():
        with open(caption_qa_file) as f:
            data = json.load(f)
        question = data["question"]
        for sample in data["samples"]:
            vid = sample["video_id"]
            if vid in captions:
                qa_items.append((vid, "final_caption_qa", question,
                                 sample["answer"], None))

    # 2) back_ground_change_new.json — open-ended
    bg_file = data_dir / "back_ground_change_new.json"
    if bg_file.exists():
        with open(bg_file) as f:
            data = json.load(f)
        question = data["question"]
        for sample in data["samples"]:
            vid = sample["video_id"]
            if vid in captions:
                qa_items.append((vid, "back_ground_change_new", question,
                                 sample["answer"], None))

    # 3) object.json — open-ended
    obj_file = data_dir / "object.json"
    if obj_file.exists():
        with open(obj_file) as f:
            data = json.load(f)
        question = data["question"]
        for sample in data["samples"]:
            vid = sample["video_id"]
            if vid in captions:
                qa_items.append((vid, "object", question,
                                 sample["answer"], None))

    # 4) tone.json — MCQ
    tone_file = data_dir / "tone.json"
    if tone_file.exists():
        with open(tone_file) as f:
            data = json.load(f)
        question = data["question"]
        for sample in data["samples"]:
            vid = sample["video_id"]
            if vid in captions:
                qa_items.append((vid, "tone", question,
                                 sample["answer"], sample.get("options")))

    # 5) voice_source.json — MCQ
    vs_file = data_dir / "voice_source.json"
    if vs_file.exists():
        with open(vs_file) as f:
            data = json.load(f)
        question = data["question"]
        for sample in data["samples"]:
            vid = sample["video_id"]
            if vid in captions:
                qa_items.append((vid, "voice_source", question,
                                 sample["answer"], sample.get("options")))

    # 6) ocr.jsonl — OCR text list
    ocr_file = data_dir / "ocr.jsonl"
    if ocr_file.exists():
        with open(ocr_file) as f:
            for line in f:
                rec = json.loads(line)
                vid = rec["video_id"]
                if vid in captions:
                    ocr_text = "\n".join(rec["ocr"])
                    qa_items.append((vid, "ocr",
                                     "What on-screen text appears in the video?",
                                     ocr_text, None))

    print(f"  Total QA items to score: {len(qa_items)}")
    dim_counts = defaultdict(int)
    for _, dim, _, _, _ in qa_items:
        dim_counts[dim] += 1
    for dim, cnt in sorted(dim_counts.items()):
        print(f"    {dim}: {cnt}")

    # Score with LLM judge
    all_results = []
    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futures = {}
        for vid, dim, question, gt_answer, options in qa_items:
            fut = pool.submit(
                score_one_item,
                vid, captions[vid], dim, question, gt_answer, options,
                args.judge,
            )
            futures[fut] = (vid, dim)

        for fut in tqdm(as_completed(futures), total=len(futures), desc="Scoring"):
            try:
                result = fut.result()
                if result is not None:
                    all_results.append(result)
            except Exception as e:
                vid, dim = futures[fut]
                print(f"  ERROR {vid}/{dim}: {e}")

    # Aggregate scores
    cat_scores = defaultdict(list)  # category → list of scores
    dim_scores = defaultdict(list)  # dimension → list of scores

    for r in all_results:
        cat_scores[r["category"]].append(r["score"])
        dim_scores[r["dimension"]].append(r["score"])

    def _avg(lst: list[float]) -> float:
        return sum(lst) / len(lst) if lst else 0.0

    cat_means = {cat: round(_avg(scores), 2) for cat, scores in sorted(cat_scores.items())}
    dim_means = {dim: round(_avg(scores), 2) for dim, scores in sorted(dim_scores.items())}

    # Overall = average of category means (visual, audio, details)
    # Scale to 0-100 for consistency with the benchmark table (which uses percentage of 10)
    cat_means_pct = {cat: round(mean * 10, 2) for cat, mean in cat_means.items()}
    all_cat_scores = [v for v in cat_means_pct.values()]
    overall = round(sum(all_cat_scores) / len(all_cat_scores), 2) if all_cat_scores else 0.0

    summary = {
        "benchmark": "UGC-VideoCap",
        "judge_model": args.judge,
        "n_videos": len(captions),
        "n_scored": len(all_results),
        "overall": overall,
        "category_scores": cat_means_pct,
        "dimension_scores": {dim: round(mean * 10, 2) for dim, mean in dim_means.items()},
    }

    with open(args.output, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"UGC-VideoCap Results ({len(captions)} videos, {len(all_results)} items scored)")
    print(f"  Overall:  {overall:.2f}")
    for cat, score in sorted(cat_means_pct.items()):
        print(f"  {cat:10s}: {score:.2f}")
    print(f"\nPer-dimension:")
    for dim, mean in sorted(dim_means.items()):
        print(f"  {dim:25s}: {mean*10:.2f} (n={len(dim_scores[dim])})")
    print(f"{'='*60}")
    print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()
