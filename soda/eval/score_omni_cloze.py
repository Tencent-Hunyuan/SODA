#!/usr/bin/env python3
"""Score Omni-Cloze benchmark: LLM judges map captions → cloze blanks → compute accuracy.

Pipeline:
  1. Read inference output (each line has "response" = model's detailed caption)
  2. For each sample, call LLM judge to fill cloze blanks based on the caption
  3. Compute accuracy (overall + per-modality + per-subcategory)

Usage:
    python -m soda.eval.score_omni_cloze \\
        --input outputs/eval/MODEL/omni_cloze_output.jsonl \\
        --output outputs/eval/MODEL/omni_cloze_scores.json \\
        --judge gemini-2.5-pro \\
        --max-workers 16

The judge endpoint is configured via JUDGE_BASE_URL / JUDGE_API_KEY
(see ``soda/eval/judge.py``).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from tqdm import tqdm

from soda.eval.judge import auth_headers, chat_completions_url, extra_body, require_api_key


def _is_gemini(judge: str) -> bool:
    return "gemini" in judge.lower()

# ---------------------------------------------------------------------------
# LLM Judge prompt (from Omni-Cloze official)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = "You are a helpful assistant."

INPUT_PROMPT_TEMPLATE = """
You will be given two inputs:  
1. A cloze (fill-in-the-blank) task, consisting of a passage describing a scene, with {number} blanks. Each blank has 5 possible choices (A-D are specific contents, E means "not given").  
2. A caption ( {modality} description of the scene).

Your task:  
- Carefully read the caption and use it to determine the correct answer for each blank.  
- If the caption mentions the information corresponding to a blank, choose the matching option (A-D).  
- If the caption does NOT mention that detail and it cannot be reasonably inferred from the given information, choose E ("not given").  
- Only use general/common knowledge reasoning if it is strongly justified (for example, hearing a V10 engine can suggest a roadster).  
- Unless the information is fully certain, do NOT guess.  
- For each blank, output the letter (A/B/C/D/E) along with the answer.  
- Output the final answer as a JSON object where keys are the blank numbers (as strings) and values are the option letters with the answer. 
- Do NOT include any explanation or extra text in your output. 

**Output format example:**
```json
{{
    "1": "A: xxx",
    "2": "E: xxx",
    "3": "D: xxx"
    // ... until {number}
}}
```

Now process the following input:

Cloze passage:
{cloze}

Caption:
{prediction}

Output:
""".strip()


def check_format(parsed: dict, number: int) -> bool:
    if not isinstance(parsed, dict):
        return False
    expected_keys = {str(i) for i in range(1, number + 1)}
    allowed_values = {"A", "B", "C", "D", "E"}
    if set(parsed.keys()) != expected_keys:
        return False
    for k, v in parsed.items():
        if ":" not in v:
            return False
        v_letter = v.split(":")[0].strip()
        if v_letter not in allowed_values:
            return False
    return True


def call_judge(
    judge_model: str,
    cloze_data: dict,
    number: int,
    prediction: str,
    modality: str = "audio-visual",
    max_retries: int = 10,
    retry_wait: float = 0.2,
) -> dict | None:
    prompt = INPUT_PROMPT_TEMPLATE.format(
        cloze=json.dumps(cloze_data, ensure_ascii=False),
        number=number,
        prediction=prediction,
        modality=modality,
    )

    url = chat_completions_url()
    headers = auth_headers()
    body = {
        "model": judge_model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "temperature": 0.0,
        # 8192 (was 2048) — long captions (~3-5k chars) sometimes need the
        # judge to quote substantial chunks back, which truncates the JSON
        # at 2048 tokens and then `json.loads` raises "Unterminated string".
        "max_tokens": 8192,
    }
    body.update(extra_body())
    # response_format=json_object is OpenAI-only; some Gemini gateways reject it.
    if not _is_gemini(judge_model):
        body["response_format"] = {"type": "json_object"}

    for attempt in range(max_retries):
        try:
            resp = requests.post(url, headers=headers, json=body, timeout=120)
            if resp.status_code == 200:
                data = resp.json()
                if data.get("choices"):
                    content = data["choices"][0].get("message", {}).get("content", "").strip()
                    finish = data["choices"][0].get("finish_reason", "")
                    # Gemini may wrap JSON in ```json ... ``` fences; strip them.
                    if content.startswith("```"):
                        content = content.strip("`")
                        if content.lower().startswith("json"):
                            content = content[4:].lstrip()
                        # remove possible trailing fence
                        if content.endswith("```"):
                            content = content[:-3].rstrip()
                    # Robust JSON extraction: Gemini may prepend prose
                    # ("Here is the result:") or interleave fences. Pull the
                    # first balanced top-level {...} object.
                    try:
                        parsed = json.loads(content)
                    except json.JSONDecodeError as je:
                        # Robust extraction: pull out the substring between
                        # the FIRST '{' and the LAST '}'. This handles cases
                        # where Gemini prepended prose ("Here is the JSON:"),
                        # left a stray fence, or appended a trailing comment.
                        i, j = content.find("{"), content.rfind("}")
                        if i != -1 and j > i:
                            try:
                                parsed = json.loads(content[i:j+1])
                            except Exception:
                                raise je
                        else:
                            raise je
                    if check_format(parsed, number):
                        return parsed
                    # If finish_reason indicates truncation, retry with a
                    # bit of backoff (helps on transient long-tail outputs).
                    if finish in ("length", "MAX_TOKENS"):
                        time.sleep(retry_wait)
                        continue
            elif resp.status_code == 429:
                time.sleep(2 ** attempt + 1)
                continue
            else:
                time.sleep(retry_wait)
        except Exception as e:
            time.sleep(retry_wait)
            if attempt == max_retries - 1:
                print(f"API Error after {max_retries} attempts: {e}")
    return None


def process_item(item: dict, judge_model: str) -> dict | None:
    """Process a single sample: generate cloze predictions from the caption."""
    try:
        cloze = item["meta"]["cloze"]
        # Strip answer keys from blanks before sending to judge
        cloze_copy = copy.deepcopy(cloze)
        for b in cloze_copy.get("blanks", []):
            for key in ["answer", "distractors", "answer_index", "answer_key", "required_modality"]:
                b.pop(key, None)

        prediction = item.get("model_output") or item.get("response", "")
        if not prediction:
            return None

        number = len(cloze.get("blanks", []))
        if number == 0:
            return None

        result = call_judge(judge_model, cloze_copy, number, prediction)
        if result:
            item["cloze_prediction"] = result
            return item
    except Exception as e:
        print(f"Item {item.get('id', 'unknown')} processing error: {e}")
    return None


# ---------------------------------------------------------------------------
# Scoring logic (from compute_acc.py)
# ---------------------------------------------------------------------------

def compute_scores(items: list[dict]) -> dict:
    """Compute accuracy from cloze predictions."""
    total_counts = {"correct": 0, "unknown": 0, "wrong": 0, "total": 0}
    subcat_stats = defaultdict(lambda: {"correct": 0, "unknown": 0, "wrong": 0, "total": 0})
    modality_stats = defaultdict(lambda: {"correct": 0, "unknown": 0, "wrong": 0, "total": 0})

    for item in items:
        subcat = item.get("meta", {}).get("metadata", {}).get("subcategory", "unknown")
        blanks = item.get("meta", {}).get("cloze", {}).get("blanks", [])
        predictions = item.get("cloze_prediction", {})

        for i, blank in enumerate(blanks, start=1):
            gold = blank.get("answer_key")
            pred_raw = predictions.get(str(i))
            if not pred_raw:
                continue
            pred = pred_raw.split(":")[0].strip()
            modality = blank.get("required_modality", "unknown")
            if not gold or not pred:
                continue

            total_counts["total"] += 1
            subcat_stats[subcat]["total"] += 1
            modality_stats[modality]["total"] += 1

            if pred == gold:
                total_counts["correct"] += 1
                subcat_stats[subcat]["correct"] += 1
                modality_stats[modality]["correct"] += 1
            elif pred == "E":
                total_counts["unknown"] += 1
                subcat_stats[subcat]["unknown"] += 1
                modality_stats[modality]["unknown"] += 1
            else:
                total_counts["wrong"] += 1
                subcat_stats[subcat]["wrong"] += 1
                modality_stats[modality]["wrong"] += 1

    total = total_counts["total"]
    if total == 0:
        return {"benchmark": "Omni-Cloze", "error": "no valid predictions"}

    accuracy = total_counts["correct"] / total
    score = (total_counts["correct"] - total_counts["wrong"]) / total

    modality_scores = {}
    for mod, stats in modality_stats.items():
        t = stats["total"]
        if t > 0:
            modality_scores[mod] = {
                "accuracy": stats["correct"] / t,
                "score": (stats["correct"] - stats["wrong"]) / t,
                "correct": stats["correct"],
                "unknown": stats["unknown"],
                "wrong": stats["wrong"],
                "total": t,
            }

    subcategory_scores = {}
    for sub, stats in subcat_stats.items():
        t = stats["total"]
        if t > 0:
            subcategory_scores[sub] = {
                "accuracy": stats["correct"] / t,
                "score": (stats["correct"] - stats["wrong"]) / t,
                "total": t,
            }

    return {
        "benchmark": "Omni-Cloze",
        "accuracy": accuracy,
        "score": score,
        "correct": total_counts["correct"],
        "unknown": total_counts["unknown"],
        "wrong": total_counts["wrong"],
        "total_blanks": total,
        "num_samples": len(items),
        "modality_scores": modality_scores,
        "subcategory_scores": subcategory_scores,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Score Omni-Cloze benchmark")
    parser.add_argument("--input", required=True, help="Inference output JSONL")
    parser.add_argument("--output", required=True, help="Score output JSON")
    parser.add_argument("--judge", default="gemini-2.5-pro", help="Judge model name")
    parser.add_argument("--max-workers", type=int, default=16, help="Parallel workers")
    parser.add_argument(
        "--predictions-cache", default="",
        help="Cache file for cloze predictions (JSONL). Allows resuming.",
    )
    args = parser.parse_args()

    require_api_key()

    # Read inference output
    items = []
    with open(args.input) as f:
        for line in f:
            items.append(json.loads(line))
    print(f"  Loaded {len(items)} samples from {args.input}")

    # Check for cached predictions
    cache_file = args.predictions_cache or args.input.replace("_output.jsonl", "_cloze_predictions.jsonl")
    processed_ids = set()
    cached_items = []
    if os.path.exists(cache_file):
        with open(cache_file) as f:
            for line in f:
                try:
                    d = json.loads(line)
                    cached_items.append(d)
                    processed_ids.add(d.get("id"))
                except:
                    continue
        print(f"  Found {len(cached_items)} cached predictions in {cache_file}")

    # Filter items needing processing
    items_to_process = [it for it in items if it.get("id") not in processed_ids]
    print(f"  {len(items_to_process)} items need LLM judge processing")

    # Run LLM judge
    newly_processed = []
    if items_to_process:
        with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            futures = {
                executor.submit(process_item, item, args.judge): item
                for item in items_to_process
            }
            with open(cache_file, "a") as cf:
                for future in tqdm(as_completed(futures), total=len(futures), desc="  Omni-Cloze judge"):
                    res = future.result()
                    if res:
                        newly_processed.append(res)
                        cf.write(json.dumps(res, ensure_ascii=False) + "\n")
                        cf.flush()

    # Merge cached + new
    all_scored = cached_items + newly_processed
    print(f"  Total scored: {len(all_scored)} / {len(items)}")

    # Compute final scores
    scores = compute_scores(all_scored)

    # Save
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(scores, f, indent=2, ensure_ascii=False)

    # Print summary
    print(f"\n  === Omni-Cloze Results ===")
    print(f"    Accuracy: {scores.get('accuracy', 0):.2%}")
    print(f"    Score:    {scores.get('score', 0):.2%}")
    print(f"    Blanks:   {scores.get('total_blanks', 0)}")
    if "modality_scores" in scores:
        for mod, ms in scores["modality_scores"].items():
            print(f"    [{mod}] acc={ms['accuracy']:.2%} score={ms['score']:.2%} (n={ms['total']})")
    print(f"\n  Saved → {args.output}")


if __name__ == "__main__":
    main()
