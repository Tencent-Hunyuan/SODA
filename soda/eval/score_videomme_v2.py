#!/usr/bin/env python3
"""Score VideoMMEv2 (3200 MCQ over 800 videos).

Two evaluation strategies, mirroring the paper's design:

1. Capability consistency (group_type='relevance'):
   * 4 questions in each group share a single fundamental skill (e.g.
     all four probe the same Level-1 retrieval competence).
   * Per-group score:  number_correct / 4
   * Per-group strict: 1.0 if all 4 are correct, else 0.0
     (the paper's "non-linear" evaluation rewards full consistency)

2. Reasoning coherence (group_type='logic'):
   * The 4 questions form a backwards-chained reasoning sequence,
     ordered by ``group_structure`` (e.g. [1,2,3,4], [1,[2,3],4],
     [[1,2],3,4]). Brackets group questions that should be answered
     simultaneously at the same reasoning step.
   * "First-error truncation": once a step is answered incorrectly,
     all subsequent steps are recorded as 0 regardless of the model's
     actual choice (a guess at step k that depends on a wrong step
     k-1 carries no signal).
   * Per-group score:    truncated_correct / 4
   * Per-group strict:   1.0 if all 4 correct, else 0.0

Top-level metrics:
  * accuracy             — raw correct / total over all 3200 QA
  * group_score          — mean per-group score (relevance + logic combined)
  * relevance_score      — mean per-group score on relevance only
  * relevance_strict     — mean per-group strict (all-4-correct rate)
  * logic_score          — mean per-group score with first-error truncation
  * logic_strict         — mean per-group strict
  * by_level             — accuracy at L1 / L2 / L3 (subset of QA with non-null level)

Usage::

    python -m soda.eval.score_videomme_v2 \
        --input outputs/eval/videomme_v2_output.jsonl \
        --output outputs/eval/videomme_v2_scores.json
"""
from __future__ import annotations

import argparse
import ast
import json
import re
from collections import defaultdict
from pathlib import Path


# ---------------------------------------------------------------------------
# Answer-letter parsing
# ---------------------------------------------------------------------------

_LETTER_RE = re.compile(r"\b([A-Z])\b")
_OPTION_LINE_RE = re.compile(r"^\s*([A-Z])[\.\):、]", re.MULTILINE)


def _parse_letter(text: str | None, num_options: int = 26) -> str | None:
    """Extract the chosen option letter from a model's free-form output.

    Strategy:
      1. Strip and look at the first non-empty line; if it begins with a
         single uppercase letter (optionally followed by ``.``/``)``/``:``),
         return that letter.
      2. Otherwise scan the whole output for the first standalone uppercase
         letter that's within the option range.

    Returns ``None`` when no recognisable letter was found.
    """
    if not text:
        return None
    text = text.strip()
    if not text:
        return None

    # The prompt asks the model to put the letter on the first line.
    first_line = text.splitlines()[0].strip()
    # ``A`` / ``A.`` / ``A)`` / ``Answer: A``
    m = re.match(r"(?:answer\s*[:：]\s*)?\(?([A-Z])\)?(?:[\.\):、]|\b)", first_line)
    if m:
        cand = m.group(1)
        if 0 <= ord(cand) - ord("A") < num_options:
            return cand

    # Fallback: first standalone uppercase letter anywhere.
    for m in _LETTER_RE.finditer(text):
        cand = m.group(1)
        if 0 <= ord(cand) - ord("A") < num_options:
            return cand

    return None


def _count_options(options: str) -> int:
    """Count how many option lines are present (A, B, C, ...)."""
    if not options:
        return 8  # default upper bound
    letters = set(_OPTION_LINE_RE.findall(options))
    if not letters:
        # Fall back to counting lines that look like options.
        return max(2, sum(1 for ln in options.splitlines() if ln.strip()))
    return len(letters)


# ---------------------------------------------------------------------------
# Group-structure aware scoring for the ``logic`` groups
# ---------------------------------------------------------------------------

def _flatten_structure(structure) -> list[list[int]]:
    """Turn ``[1,[2,3],4]`` into ``[[1],[2,3],[4]]`` — an ordered list of
    reasoning steps, each step being a set of simultaneous questions.

    For ``relevance`` groups the structure is the literal int 4, meaning
    "4 independent questions"; we return one step per question.
    """
    if isinstance(structure, str):
        try:
            structure = ast.literal_eval(structure)
        except (SyntaxError, ValueError):
            structure = None

    if isinstance(structure, int):
        # ``4`` ↔ four independent questions (relevance groups)
        return [[k] for k in range(1, structure + 1)]

    if isinstance(structure, (list, tuple)):
        steps: list[list[int]] = []
        for item in structure:
            if isinstance(item, (list, tuple)):
                steps.append([int(x) for x in item])
            else:
                steps.append([int(item)])
        return steps

    # Last resort: assume 4 sequential questions.
    return [[1], [2], [3], [4]]


def _truncate_logic(per_q_correct: dict[int, bool], structure) -> dict[int, bool]:
    """Apply first-error truncation: once any step has a wrong answer,
    all later steps are forced to wrong.
    """
    steps = _flatten_structure(structure)
    out = dict(per_q_correct)
    truncated = False
    for step in steps:
        if truncated:
            for q in step:
                out[q] = False
            continue
        # A step is "passed" iff every question in the step is correct.
        if not all(out.get(q, False) for q in step):
            truncated = True
            for q in step:
                out[q] = False
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Score VideoMMEv2")
    parser.add_argument("--input", type=str, required=True,
                        help="Inference output JSONL (videomme_v2_output.jsonl)")
    parser.add_argument("--output", type=str, required=True,
                        help="Where to write the JSON summary")
    args = parser.parse_args()

    records: list[dict] = []
    with open(args.input) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))

    if not records:
        raise SystemExit(f"ERROR: no records in {args.input}")

    # Per-QA correctness
    per_qa: list[dict] = []
    for rec in records:
        meta = rec.get("meta", {}) or {}
        gt = (meta.get("answer") or "").strip().upper()
        n_opts = _count_options(meta.get("options", ""))
        pred = _parse_letter(rec.get("model_output"), num_options=n_opts)
        correct = bool(pred and pred == gt)
        per_qa.append({
            "video_id": meta.get("video_id"),
            "question_id": meta.get("question_id") or rec.get("id"),
            "group_type": meta.get("group_type"),
            "group_structure": meta.get("group_structure"),
            "level": meta.get("level"),
            "gt": gt,
            "pred": pred,
            "correct": correct,
            "n_options": n_opts,
        })

    n = len(per_qa)
    n_correct = sum(1 for r in per_qa if r["correct"])
    n_unparseable = sum(1 for r in per_qa if r["pred"] is None)

    # ---- Group reconstruction ------------------------------------------
    # Each group = one (video_id, group_type, group_structure) triple,
    # which exactly maps to the 4 questions in the parquet.
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in per_qa:
        key = (r["video_id"], r["group_type"], str(r["group_structure"]))
        groups[key].append(r)

    relevance_scores: list[float] = []
    relevance_strict: list[float] = []
    logic_scores: list[float] = []
    logic_strict: list[float] = []
    all_group_scores: list[float] = []

    for key, items in groups.items():
        items_sorted = sorted(
            items,
            key=lambda r: int(str(r["question_id"]).split("-")[-1]),
        )
        per_q = {
            int(str(r["question_id"]).split("-")[-1]): r["correct"]
            for r in items_sorted
        }
        gtype = items_sorted[0]["group_type"]
        gstruct = items_sorted[0]["group_structure"]

        if gtype == "logic":
            truncated = _truncate_logic(per_q, gstruct)
            n_ok = sum(1 for v in truncated.values() if v)
            score = n_ok / len(items_sorted)
            strict = 1.0 if n_ok == len(items_sorted) else 0.0
            logic_scores.append(score)
            logic_strict.append(strict)
        else:  # relevance (or anything else: same handling)
            n_ok = sum(1 for v in per_q.values() if v)
            score = n_ok / len(items_sorted)
            strict = 1.0 if n_ok == len(items_sorted) else 0.0
            relevance_scores.append(score)
            relevance_strict.append(strict)

        all_group_scores.append(score)

    # ---- Per-level accuracy --------------------------------------------
    by_level: dict[str, dict] = {}
    for lvl in (1, 2, 3):
        sub = [r for r in per_qa if r["level"] == lvl]
        if sub:
            by_level[f"L{lvl}"] = {
                "n": len(sub),
                "accuracy": round(sum(r["correct"] for r in sub) / len(sub), 4),
            }

    # ---- Optional: per-(group_type) breakdown for logic structures -----
    by_logic_struct: dict[str, dict] = {}
    for key, items in groups.items():
        gtype = items[0]["group_type"]
        if gtype != "logic":
            continue
        struct_str = str(items[0]["group_structure"])
        bucket = by_logic_struct.setdefault(struct_str, {"n_groups": 0, "scores": []})
        bucket["n_groups"] += 1
        items_sorted = sorted(
            items, key=lambda r: int(str(r["question_id"]).split("-")[-1])
        )
        per_q = {
            int(str(r["question_id"]).split("-")[-1]): r["correct"]
            for r in items_sorted
        }
        truncated = _truncate_logic(per_q, items[0]["group_structure"])
        bucket["scores"].append(
            sum(1 for v in truncated.values() if v) / len(items_sorted)
        )
    for struct_str, bucket in by_logic_struct.items():
        bucket["mean_score"] = round(sum(bucket["scores"]) / len(bucket["scores"]), 4)
        del bucket["scores"]

    # ---- Summary --------------------------------------------------------
    def _mean(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    summary = {
        "benchmark": "Video-MME-v2",
        "n_questions": n,
        "n_groups": len(groups),
        "n_unparseable": n_unparseable,
        "accuracy": round(n_correct / n, 4) if n else 0.0,
        "group_score": _mean(all_group_scores),
        "relevance": {
            "n_groups": len(relevance_scores),
            "score": _mean(relevance_scores),
            "strict_all4": _mean(relevance_strict),
        },
        "logic": {
            "n_groups": len(logic_scores),
            "score": _mean(logic_scores),
            "strict_all4": _mean(logic_strict),
            "by_structure": by_logic_struct,
        },
        "by_level": by_level,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Console report
    print("=" * 64)
    print(f"VideoMMEv2 — {n} QA / {len(groups)} groups")
    print(f"  Raw accuracy:                {summary['accuracy']:.2%}")
    print(f"  Group score (combined):      {summary['group_score']:.2%}")
    print(f"  Relevance score:             {summary['relevance']['score']:.2%} "
          f"(strict all-4: {summary['relevance']['strict_all4']:.2%}, "
          f"n_groups={summary['relevance']['n_groups']})")
    print(f"  Logic score (truncated):     {summary['logic']['score']:.2%} "
          f"(strict all-4: {summary['logic']['strict_all4']:.2%}, "
          f"n_groups={summary['logic']['n_groups']})")
    if by_logic_struct:
        for s, info in by_logic_struct.items():
            print(f"    {s:>14s}: {info['mean_score']:.2%} (n={info['n_groups']})")
    if by_level:
        print(f"  Per-level accuracy:")
        for lvl, info in by_level.items():
            print(f"    {lvl}: {info['accuracy']:.2%} (n={info['n']})")
    if n_unparseable:
        print(f"  Unparseable outputs:         {n_unparseable}/{n}")
    print(f"Saved to: {out_path}")
    print("=" * 64)


if __name__ == "__main__":
    main()
