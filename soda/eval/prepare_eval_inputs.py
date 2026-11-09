#!/usr/bin/env python3
"""Prepare standardized JSONL inputs for each benchmark.

For caption-eval benchmarks (Omni-Cloze / VCapsBench-Omni / UGC-VideoCap):
  → each line: {"id", "video_path", "prompt", "benchmark", "meta"}
  → model generates a single detailed caption per video

For QA benchmarks (VideoHallucer / Video-MME v2):
  → each line: {"id", "video_path", "prompt", "benchmark", "meta"}
  → model outputs an answer choice

Usage:
    python -m soda.eval.prepare_eval_inputs                     # all benchmarks
    python -m soda.eval.prepare_eval_inputs --only omni_cloze   # single benchmark
    python -m soda.eval.prepare_eval_inputs --list              # show what's available
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pyarrow.parquet as pq

BENCHMARKS_ROOT = Path("data/benchmarks")
OUTPUT_ROOT = Path("outputs/eval")

# ---------------------------------------------------------------------------
# Caption prompt — same across all caption-eval benchmarks
# ---------------------------------------------------------------------------

CAPTION_PROMPT = (
    "You are a meticulous video describer for downstream video QA and "
    "caption-based hallucination evaluation. Watch and listen to the entire "
    "clip (treat it as one continuous segment) and write a DETAILED English "
    "description that captures every fact a viewer could later be quizzed on. "
    "Aim for 400-600 words.\n"
    "\n"
    "Content (cover ALL of these in order):\n"
    "  1. Subjects and setting — open with the location/scene and the visible "
    "people/objects, including counts, clothing, distinguishing attributes, "
    "sizes, and shapes.\n"
    "  2. Temporal events — narrate the actions and state changes in the order "
    "they occur.\n"
    "  3. Camera work and visual style — describe camera movement (pan, tilt, "
    "zoom, tracking, handheld, static), shot types (close-up, medium, wide), "
    "depth of field, transitions, color grading, and overall visual style.\n"
    "  4. Lighting and atmosphere — lighting conditions and mood.\n"
    "  5. Speech and audio — quote dialogue verbatim; describe music and sound "
    "effects; if a category is absent, state it explicitly.\n"
    "  6. On-screen text — copy verbatim without translation.\n"
    "\n"
    "Rules: no hedging words, no absolute timestamps, viewer/camera-relative "
    "spatial directions, describe only what is visible/audible.\n"
    "\n"
    "Output ONLY the prose description in English."
)

def _has_audio_track(video_path: str) -> bool:
    """Return True iff the file has at least one decodable audio stream.

    Used by audio/AV benchmarks (vcapsbench_omni) to enforce that every
    evaluation sample carries a real audio track. We deliberately do NOT
    fall back to visual-only inference, so a strict pre-filter is required
    upstream.
    """
    try:
        import av  # PyAV
    except ImportError:
        # If PyAV is unavailable, refuse to silently skip the check —
        # raise so the caller can install it instead of producing a
        # contaminated eval set.
        raise RuntimeError(
            "PyAV is required for strict audio-track verification "
            "(install: pip install av)"
        )
    try:
        container = av.open(video_path)
        try:
            return any(s.type == "audio" for s in container.streams)
        finally:
            container.close()
    except Exception:
        return False


def _resolve_vcapsbench_video(rec: dict, bench_dir: Path) -> str | None:
    """VCapsBench-Omni reuses the VCapsBench videos. Look for the clip at the
    path stored in the record, then under ``<bench_dir>/videos/`` and the
    sibling ``vcapsbench/videos/`` directory."""
    name = os.path.basename(rec.get("video_path") or rec["video_id"])
    candidates = [
        rec.get("video_path") or "",
        bench_dir / "videos" / name,
        bench_dir.parent / "vcapsbench" / "videos" / name,
    ]
    for cand in candidates:
        if cand and Path(cand).exists():
            return str(cand)
    return None


def _prepare_vcapsbench_omni(bench_dir: Path, out_dir: Path) -> int:
    """VCapsBench-Omni: generate caption → 3-modality binary QA scoring.

    Strict audio policy: any video without a decodable audio track is
    skipped at preparation time, so downstream inference never has to
    fall back to visual-only mode.
    """
    data_file = bench_dir / "data" / "VCapsBench_Omni.jsonl"
    if not data_file.exists():
        print(f"  [vcapsbench_omni] data not found: {data_file}")
        return 0

    out_file = out_dir / "vcapsbench_omni_input.jsonl"
    count = 0
    skipped_missing = 0
    skipped_no_audio = 0
    with open(out_file, "w") as f:
        with open(data_file) as df:
            for line in df:
                rec = json.loads(line)
                video_id = rec["video_id"]
                video_path = _resolve_vcapsbench_video(rec, bench_dir)
                if video_path is None:
                    skipped_missing += 1
                    continue
                if not _has_audio_track(video_path):
                    skipped_no_audio += 1
                    continue
                # Combine all QA dimensions into flat lists
                # visual_qa is already flat: ["dim*question*answer", ...]
                # audio_qa_flat / av_joint_qa_flat follow same format
                all_qa = (
                    rec.get("visual_qa", [])
                    + rec.get("audio_qa_flat", [])
                    + rec.get("av_joint_qa_flat", [])
                )
                row = {
                    "id": video_id,
                    "video_path": video_path,
                    "prompt": CAPTION_PROMPT,
                    "benchmark": "vcapsbench_omni",
                    "meta": {
                        "qa": all_qa,
                        "visual_qa": rec.get("visual_qa", []),
                        "audio_qa_flat": rec.get("audio_qa_flat", []),
                        "av_joint_qa_flat": rec.get("av_joint_qa_flat", []),
                        "source": rec.get("source", ""),
                        "duration": rec.get("duration", 0),
                    },
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
    print(
        f"  [vcapsbench_omni] {count} records → {out_file}  "
        f"(skipped: {skipped_missing} missing files, "
        f"{skipped_no_audio} without audio track)"
    )
    return count


UGC_VIDEOCAP_PROMPT = (
    "You are given a short video with both audio and visual content. "
    "Write a detailed and coherent paragraph that naturally integrates all modalities. "
    "Your description should include: (1) the primary scene and background setting; "
    "(2) key characters or objects and their actions or interactions; "
    "(3) significant audio cues such as voices, background music, sound effects, and their emotional tone; "
    "(4) any on-screen text (OCR) and its role in the video context; and "
    "(5) the overall theme or purpose of the video. "
    "Ensure the output is a fluent and objective paragraph, not a bullet-point list, "
    "and captures the video's content in a human-like, narrative style."
)


def _prepare_ugc_videocap(bench_dir: Path, out_dir: Path) -> int:
    """UGC-VideoCap: ~999 TikTok videos, generate omnimodal caption → multi-dim scoring."""
    # Videos are nested: videos/UGC_VideoCap/video/{id}.mp4
    vid_dir = bench_dir / "videos" / "UGC_VideoCap" / "video"
    if not vid_dir.exists():
        # fallback to flat layout
        vid_dir = bench_dir / "videos"
    caption_qa_file = bench_dir / "final_caption_qa.json"
    if not caption_qa_file.exists():
        print(f"  [ugc_videocap] data not found: {caption_qa_file}")
        return 0

    # Collect all video IDs from the caption QA file
    with open(caption_qa_file) as f:
        data = json.load(f)

    out_file = out_dir / "ugc_videocap_input.jsonl"
    count = 0
    with open(out_file, "w") as f:
        for sample in data["samples"]:
            video_id = sample["video_id"]
            video_path = vid_dir / f"{video_id}.mp4"
            if not video_path.exists():
                continue
            row = {
                "id": video_id,
                "video_path": str(video_path),
                "prompt": UGC_VIDEOCAP_PROMPT,
                "benchmark": "ugc_videocap",
                "meta": {},
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    print(f"  [ugc_videocap] {count} records → {out_file}")
    return count


# ---------------------------------------------------------------------------
# VideoMMEv2: 800 videos × 4 MCQ = 3200 questions
# Output a single answer letter (A-H) for each question.
# ---------------------------------------------------------------------------

VIDEOMME_V2_PROMPT_TMPL = (
    "You will watch a video and answer a multiple-choice question.\n"
    "Output ONLY the letter of the best option (A, B, C, D, ...) on a single "
    "line, with no explanation or extra text.\n"
    "\n"
    "Question: {question}\n"
    "Options:\n"
    "{options}\n"
    "\n"
    "Answer:"
)


def _prepare_videomme_v2(bench_dir: Path, out_dir: Path) -> int:
    """VideoMMEv2: 3200 MCQ over 800 videos. Each question becomes one record.

    The grouping metadata (group_type / group_structure / level) is preserved
    in ``meta`` so the scorer can reconstruct capability-consistency and
    reasoning-coherence groups.
    """
    parquet = bench_dir / "test.parquet"
    if not parquet.exists():
        print(f"  [videomme_v2] parquet not found: {parquet}")
        return 0

    # Videos may live under ``videos_extracted/`` (after running
    # extract_benchmark_videos.py) or directly under ``videos/``.
    vid_dir = bench_dir / "videos_extracted"
    if not vid_dir.exists() or not list(vid_dir.glob("*.mp4")):
        alt = bench_dir / "videos"
        if alt.exists() and list(alt.glob("*.mp4")):
            vid_dir = alt

    table = pq.read_table(parquet)
    cols = {name: table.column(name).to_pylist() for name in table.column_names}

    out_file = out_dir / "videomme_v2_input.jsonl"
    count = 0
    missing_video = 0
    with open(out_file, "w") as f:
        for i in range(table.num_rows):
            video_id = cols["video_id"][i]
            video_path = vid_dir / f"{video_id}.mp4"
            if not video_path.exists():
                missing_video += 1
                continue

            question = cols["question"][i]
            options = cols["options"][i]
            answer = cols["answer"][i]
            qid = cols["question_id"][i]

            prompt = VIDEOMME_V2_PROMPT_TMPL.format(
                question=question.strip(),
                options=options.strip() if isinstance(options, str) else str(options),
            )

            level = cols["level"][i]
            # parquet → python: NaN comes through as float('nan'); normalise.
            try:
                if level is None or (isinstance(level, float) and level != level):
                    level_out = None
                else:
                    level_out = int(level)
            except (TypeError, ValueError):
                level_out = None

            row = {
                "id": qid,
                "video_path": str(video_path),
                "prompt": prompt,
                "benchmark": "videomme_v2",
                "max_new_tokens": 16,
                "meta": {
                    "video_id": video_id,
                    "question_id": qid,
                    "question": question,
                    "options": options,
                    "answer": answer,
                    "group_type": cols["group_type"][i],
                    "group_structure": cols["group_structure"][i],
                    "level": level_out,
                    "second_head": cols.get("second_head", [None] * table.num_rows)[i],
                    "third_head": cols.get("third_head", [None] * table.num_rows)[i],
                    "url": cols.get("url", [None] * table.num_rows)[i],
                },
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1

    if missing_video:
        print(f"  [videomme_v2] WARNING: {missing_video} questions skipped (video mp4 missing)")
    print(f"  [videomme_v2] {count} records → {out_file}")
    return count


# ---------------------------------------------------------------------------
# Omni-Cloze: 2320 videos, generate caption → cloze MCQ scoring
# ---------------------------------------------------------------------------

OMNI_CLOZE_PROMPT = (
    "You are given a video with both audio and visual content. "
    "Write a highly DETAILED English description that captures every visual and "
    "auditory detail a viewer could later be quizzed on. "
    "Cover: (1) visual scene, objects, people, colors, textures, on-screen text; "
    "(2) audio content — narration/dialogue (quote verbatim), music style/tempo, "
    "sound effects, accents, audio quality; (3) temporal sequence of events; "
    "(4) camera work, transitions, visual style. "
    "Aim for 500-800 words. Output ONLY the prose description in English."
)


def _prepare_omni_cloze(bench_dir: Path, out_dir: Path) -> int:
    """Omni-Cloze: 2320 videos, generate detailed caption → cloze fill-in-the-blank scoring."""
    vid_dir = bench_dir / "videos"
    data_file = bench_dir / "omni_cloze.jsonl"
    if not data_file.exists():
        print(f"  [omni_cloze] data not found: {data_file}")
        return 0

    out_file = out_dir / "omni_cloze_input.jsonl"
    count = 0
    with open(out_file, "w") as f:
        with open(data_file) as df:
            for line in df:
                rec = json.loads(line)
                uuid = rec["uuid"]
                # video_path in source is relative like "./videos/0002327.mp4"
                video_rel = rec.get("video_path", "")
                video_filename = os.path.basename(video_rel)
                video_path = vid_dir / video_filename
                if not video_path.exists():
                    continue
                row = {
                    "id": str(uuid),
                    "video_path": str(video_path),
                    "prompt": OMNI_CLOZE_PROMPT,
                    "benchmark": "omni_cloze",
                    "meta": {
                        "uuid": uuid,
                        "cloze": rec.get("cloze", {}),
                        "metadata": rec.get("metadata", {}),
                    },
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
    print(f"  [omni_cloze] {count} records → {out_file}")
    return count


# ---------------------------------------------------------------------------
# VideoHallucer: 5 core subsets (object_relation / temporal / semantic_detail /
# external_factual / external_nonfactual), each with paired (basic, hallucination)
# binary yes/no QAs. + interaction (124 pairs) and fact_detect_yn (50 pairs)
# as extras. Total: ~1174 pairs ≈ 2348 binary VQA records.
# ---------------------------------------------------------------------------

VIDEOHALLUCER_SUBSETS = [
    # (subset_name, json_filename, is_core)
    ("object_relation",     "object_relation.json",     True),
    ("temporal",            "temporal.json",            True),
    ("semantic_detail",     "semantic_detail.json",     True),
    ("external_factual",    "external_factual.json",    True),
    ("external_nonfactual", "external_nonfactual.json", True),
    ("interaction",         "interaction.json",         False),
    ("fact_detect",         "fact_detect_yn.json",      False),
]

VIDEOHALLUCER_PROMPT_TMPL = (
    "Watch the video carefully and answer the following question.\n"
    "Output ONLY a single word: \"yes\" or \"no\". No explanation.\n"
    "\n"
    "Question: {question}\n"
    "Answer:"
)


def _prepare_videohallucer(bench_dir: Path, out_dir: Path) -> int:
    """VideoHallucer: paired binary yes/no VQA for hallucination detection.

    Each JSON entry has {basic: {video, question, answer}, hallucination:
    {video, question, answer}, type?}. The basic / hallucination videos
    can differ (e.g. semantic_detail uses _a / _b clips).

    We emit one inference record per question (so 2 per pair), tagging
    each record with subset / pair_id / role (basic|hallucination), so
    the scorer can re-pair them and compute Basic / Hallucinated / Overall.
    """
    out_file = out_dir / "videohallucer_input.jsonl"
    count = 0
    missing_video = 0
    with open(out_file, "w") as f:
        for subset, fname, is_core in VIDEOHALLUCER_SUBSETS:
            sub_dir = bench_dir / subset
            data_file = sub_dir / fname
            if not data_file.exists():
                print(f"  [videohallucer/{subset}] data not found: {data_file}")
                continue
            # Videos may live under <subset>/videos/<name>.mp4 (HF release
            # layout) or directly under <subset>/<name>.mp4. Try both.
            video_dirs = [sub_dir / "videos", sub_dir]
            with open(data_file) as df:
                items = json.load(df)
            for pair_idx, item in enumerate(items):
                pair_id = f"{subset}-{pair_idx:04d}"
                for role in ("basic", "hallucination"):
                    sub = item.get(role) or {}
                    video_name = sub.get("video", "")
                    question = (sub.get("question") or "").strip()
                    answer = (sub.get("answer") or "").strip().lower()
                    if not video_name or not question or answer not in ("yes", "no"):
                        continue
                    video_path = None
                    for vdir in video_dirs:
                        cand = vdir / video_name
                        if cand.exists():
                            video_path = cand
                            break
                    if video_path is None:
                        missing_video += 1
                        continue
                    record = {
                        "id": f"{pair_id}-{role}",
                        "video_path": str(video_path),
                        "prompt": VIDEOHALLUCER_PROMPT_TMPL.format(question=question),
                        "benchmark": "videohallucer",
                        "max_new_tokens": 16,
                        "meta": {
                            "subset": subset,
                            "is_core": is_core,
                            "pair_id": pair_id,
                            "role": role,           # basic | hallucination
                            "video_name": video_name,
                            "question": question,
                            "answer": answer,       # yes | no  (ground truth)
                            "type": item.get("type", ""),
                        },
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    count += 1
    if missing_video:
        print(f"  [videohallucer] WARNING: {missing_video} questions skipped (video mp4 missing)")
    print(f"  [videohallucer] {count} records → {out_file}")
    return count


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

BENCHMARK_FNS = {
    "vcapsbench_omni": _prepare_vcapsbench_omni,
    "ugc_videocap": _prepare_ugc_videocap,
    "videomme_v2": _prepare_videomme_v2,
    "omni_cloze": _prepare_omni_cloze,
    "videohallucer": _prepare_videohallucer,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare eval input JSONLs")
    parser.add_argument(
        "--only", choices=list(BENCHMARK_FNS.keys()), nargs="+",
        action="extend",
        help="Prepare for specific benchmark(s) only",
    )
    parser.add_argument("--list", action="store_true", help="List available benchmarks")
    parser.add_argument(
        "--root", type=Path, default=BENCHMARKS_ROOT,
        help=f"Benchmarks data root (default: {BENCHMARKS_ROOT})",
    )
    parser.add_argument(
        "--output", type=Path, default=OUTPUT_ROOT,
        help=f"Output directory (default: {OUTPUT_ROOT})",
    )
    args = parser.parse_args()

    # Some benchmarks live under a non-canonical directory name on disk
    DIR_OVERRIDES = {
        "vcapsbench_omni": "vcapsbench-omni",
        "ugc_videocap": "UGC-VideoCap",
        "videomme_v2": "VideoMMEv2",
        "omni_cloze": "Omni-Cloze",
        "videohallucer": "hallucination/VideoHallucer",
    }

    if args.list:
        for name in BENCHMARK_FNS:
            bench_dir = args.root / DIR_OVERRIDES.get(name, name)
            status = "found" if bench_dir.exists() else "missing"
            print(f"  {name:15s} — {status}")
        return

    targets = args.only if args.only else list(BENCHMARK_FNS.keys())
    args.output.mkdir(parents=True, exist_ok=True)

    print(f"Preparing eval inputs → {args.output}")
    print()
    total = 0
    for name in targets:
        bench_dir = args.root / DIR_OVERRIDES.get(name, name)
        if not bench_dir.exists():
            print(f"  [{name}] not found at {bench_dir}, skipping")
            continue
        count = BENCHMARK_FNS[name](bench_dir, args.output)
        total += count
        print()

    print(f"Total: {total} inference records prepared.")


if __name__ == "__main__":
    main()
