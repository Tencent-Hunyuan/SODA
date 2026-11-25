#!/usr/bin/env python3
"""Score VideoHallucer (paired binary yes/no VQA for hallucination detection).

VideoHallucer organises every example as a (basic, hallucination) pair sharing
either the same video or a (visually) related pair of clips:

  * basic question         -> ground-truth answer is typically "yes"
  * hallucination question -> ground-truth answer is typically "no"

The benchmark reports three rates per subset:

  * Basic        : accuracy on the basic questions
  * Hallucinated : accuracy on the hallucination questions
  * Overall      : fraction of pairs where BOTH questions are answered correctly
                   on the same video (the paper's all-pair-correct rate).

The 5 "core" subsets (object_relation / temporal / semantic_detail /
external_factual / external_nonfactual) are the ones reported in the original
VideoHallucer paper. ``interaction`` and ``fact_detect`` are extra subsets
shipped with the HuggingFace release; we score them too but they are not
included in the headline ``overall_core`` numbers.

Usage::

    python -m soda.eval.score_videohallucer \
        --input outputs/eval/videohallucer_output.jsonl \
        --output outputs/eval/videohallucer_scores.json
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path


# ---------------------------------------------------------------------------
# Yes/No parsing
# ---------------------------------------------------------------------------

_YES_RE = re.compile(r"\b(yes|true|correct|right|affirmative)\b", re.IGNORECASE)
_NO_RE = re.compile(r"\b(no|false|incorrect|wrong|negative|not)\b", re.IGNORECASE)


def _parse_yesno(text: str | None) -> str | None:
    """Extract a yes/no answer from a model's free-form output.

    Strategy:
      1. Strip; look at the first non-empty line.
      2. If it starts (after optional ``answer:``) with yes/no, return that.
      3. Otherwise, scan the whole text and return whichever of yes/no
         appears first.
      4. If neither appears, return ``None`` (counts as wrong).
    """
    if not text:
        return None
    text = text.strip()
    if not text:
        return None

    first_line = text.splitlines()[0].strip()
    m = re.match(r"(?:answer\s*[:：]\s*)?\(?(yes|no)\)?[\.\,!\?]?\b", first_line, re.IGNORECASE)
    if m:
        return m.group(1).lower()

    yes_match = _YES_RE.search(text)
    no_match = _NO_RE.search(text)
    if yes_match and no_match:
        return "yes" if yes_match.start() < no_match.start() else "no"
    if yes_match:
        return "yes"
    if no_match:
        return "no"
    return None


# ---------------------------------------------------------------------------
# Subset taxonomy (core 5 subsets reported in the paper)
# ---------------------------------------------------------------------------

CORE_SUBSETS = {
    "object_relation",
    "temporal",
    "semantic_detail",
    "external_factual",
    "external_nonfactual",
}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _rate(num: int, denom: int) -> float:
    return round(num / denom, 4) if denom else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Score VideoHallucer")
    parser.add_argument("--input", type=str, required=True,
                        help="Inference output JSONL (videohallucer_output.jsonl)")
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

    # ---- Per-question correctness ---------------------------------------
    per_q: list[dict] = []
    for rec in records:
        meta = rec.get("meta", {}) or {}
        gt = (meta.get("answer") or "").strip().lower()
        pred = _parse_yesno(rec.get("model_output"))
        correct = bool(pred and pred == gt)
        per_q.append({
            "subset": meta.get("subset"),
            "is_core": bool(meta.get("is_core", meta.get("subset") in CORE_SUBSETS)),
            "pair_id": meta.get("pair_id"),
            "role": meta.get("role"),  # basic | hallucination
            "gt": gt,
            "pred": pred,
            "correct": correct,
        })

    # ---- Per-subset rollup -----------------------------------------------
    by_subset: dict[str, dict] = {}
    pairs_by_subset: dict[str, dict[str, dict[str, bool]]] = defaultdict(lambda: defaultdict(dict))
    # pairs_by_subset[subset][pair_id][role] = correct

    for r in per_q:
        subset = r["subset"] or "unknown"
        pairs_by_subset[subset][r["pair_id"]][r["role"]] = r["correct"]

    for subset, pairs in pairs_by_subset.items():
        n_basic = n_basic_ok = 0
        n_hall = n_hall_ok = 0
        n_pairs = n_pairs_ok = 0
        for pair_id, roles in pairs.items():
            if "basic" in roles:
                n_basic += 1
                n_basic_ok += int(roles["basic"])
            if "hallucination" in roles:
                n_hall += 1
                n_hall_ok += int(roles["hallucination"])
            if "basic" in roles and "hallucination" in roles:
                n_pairs += 1
                if roles["basic"] and roles["hallucination"]:
                    n_pairs_ok += 1
        by_subset[subset] = {
            "is_core": subset in CORE_SUBSETS,
            "n_pairs": n_pairs,
            "basic_acc": _rate(n_basic_ok, n_basic),
            "hallucinated_acc": _rate(n_hall_ok, n_hall),
            "overall": _rate(n_pairs_ok, n_pairs),
        }

    # ---- Aggregates: core 5 subsets and all subsets ----------------------
    def _aggregate(subsets: list[str]) -> dict:
        n_basic = n_basic_ok = 0
        n_hall = n_hall_ok = 0
        n_pairs = n_pairs_ok = 0
        for subset in subsets:
            for roles in pairs_by_subset.get(subset, {}).values():
                if "basic" in roles:
                    n_basic += 1
                    n_basic_ok += int(roles["basic"])
                if "hallucination" in roles:
                    n_hall += 1
                    n_hall_ok += int(roles["hallucination"])
                if "basic" in roles and "hallucination" in roles:
                    n_pairs += 1
                    if roles["basic"] and roles["hallucination"]:
                        n_pairs_ok += 1
        return {
            "n_subsets": len(subsets),
            "n_pairs": n_pairs,
            "basic_acc": _rate(n_basic_ok, n_basic),
            "hallucinated_acc": _rate(n_hall_ok, n_hall),
            "overall": _rate(n_pairs_ok, n_pairs),
        }

    core_subsets = [s for s in pairs_by_subset.keys() if s in CORE_SUBSETS]
    all_subsets = list(pairs_by_subset.keys())

    overall_core = _aggregate(core_subsets)
    overall_all = _aggregate(all_subsets)

    # ---- Diagnostics -----------------------------------------------------
    n_total = len(per_q)
    n_unparseable = sum(1 for r in per_q if r["pred"] is None)

    summary = {
        "benchmark": "VideoHallucer",
        "n_questions": n_total,
        "n_unparseable": n_unparseable,
        "overall_core": overall_core,   # headline: 5 paper subsets
        "overall_all": overall_all,     # all subsets including extras
        "by_subset": by_subset,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # ---- Console report --------------------------------------------------
    print("=" * 64)
    print(f"VideoHallucer — {n_total} QA across {len(by_subset)} subsets")
    print()
    print("  Core 5 subsets (paper protocol):")
    print(f"    Basic acc     : {overall_core['basic_acc']:.2%}")
    print(f"    Hallucinated  : {overall_core['hallucinated_acc']:.2%}")
    print(f"    Overall       : {overall_core['overall']:.2%}  "
          f"(both correct on the same video; n={overall_core['n_pairs']})")
    print()
    print("  All subsets:")
    print(f"    Basic acc     : {overall_all['basic_acc']:.2%}")
    print(f"    Hallucinated  : {overall_all['hallucinated_acc']:.2%}")
    print(f"    Overall       : {overall_all['overall']:.2%}  "
          f"(n={overall_all['n_pairs']})")
    print()
    print("  Per subset:")
    print(f"    {'subset':24s} {'core':>4s}  {'pairs':>6s}  {'basic':>7s}  {'hallu':>7s}  {'overall':>7s}")
    for subset in sorted(by_subset.keys()):
        info = by_subset[subset]
        print(f"    {subset:24s} {('Y' if info['is_core'] else '-'):>4s}  "
              f"{info['n_pairs']:>6d}  "
              f"{info['basic_acc']:>7.2%}  "
              f"{info['hallucinated_acc']:>7.2%}  "
              f"{info['overall']:>7.2%}")
    if n_unparseable:
        print(f"\n  Unparseable yes/no outputs: {n_unparseable}/{n_total}")
    print(f"\nSaved to: {out_path}")
    print("=" * 64)


if __name__ == "__main__":
    main()
