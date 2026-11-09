"""Data contract & loaders for SODA.

The framework speaks a very narrow contract:

    {
      "video":    str | PathLike | dict,   # path/URL or qwen_vl video dict
      "question": str,
      "answer":   str | None,              # None means "unlabeled"
      "options":  list[str] | None,        # MCQ choices, optional
    }

Everything else (chat templating, vision processing, label masking, etc.) is
handled downstream — either by ms-swift's GKDTrainer (Phase B), or by
``soda.vllm_backend.VLLMGenerator`` (Phase A vLLM offline generation).
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Iterable

from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Prompts (see ``prompts.py``)
# ---------------------------------------------------------------------------

from .prompts import (
    ACADEMIC_CAPTION_INSTRUCTION,
    ACADEMIC_REVISION_PROMPT,
    ACADEMIC_TEACHER_QA_PROMPT,
)

CAPTION_INSTRUCTION = ACADEMIC_CAPTION_INSTRUCTION
REVISION_PROMPT = ACADEMIC_REVISION_PROMPT
TEACHER_QA_PROMPT = ACADEMIC_TEACHER_QA_PROMPT

ANSWER_INSTRUCTION = (
    "Answer the question based on the content above. Be concise. "
    "For multiple-choice questions, output only the option letter."
)


def make_caption_prompt(question: str | None = None, options: list[str] | None = None) -> str:
    """Prompt used when asking the model to emit a caption.

    We condition the caption on the question (and options) so the model
    emphasises QA-relevant content — this is critical for ``L_align`` to be
    meaningful.
    """
    parts = [CAPTION_INSTRUCTION]
    if question:
        parts.append(f"The user will later ask: {question}")
    if options:
        parts.append("Candidate answers: " + " | ".join(options))
    parts.append("Now produce the description:")
    return "\n".join(parts)


def make_qa_prompt(question: str, options: list[str] | None = None) -> str:
    q = f"Question: {question.strip()}"
    if options:
        opt = "\n".join(f"({chr(65 + i)}) {o}" for i, o in enumerate(options))
        q = f"{q}\n{opt}"
    return f"{q}\n\n{ANSWER_INSTRUCTION}"


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


@dataclass
class VideoQAExample:
    video: Any
    question: str
    answer: str | None = None
    options: list[str] | None = None
    # Free-form metadata carried through (e.g. dataset id).
    meta: dict[str, Any] | None = None


class VideoQADataset(Dataset):
    """Thin wrapper that normalises heterogeneous datasets into
    :class:`VideoQAExample` instances. It does **no** tokenisation; that work
    is done by the per-phase collators so they can reuse the video processor."""

    def __init__(self, examples: list[VideoQAExample]):
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> VideoQAExample:
        return self.examples[idx]


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------


def _load_jsonl(path: str) -> Iterable[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _local_path_for(url: str, cache_dir: str) -> str:
    import urllib.parse
    fname = os.path.basename(urllib.parse.urlparse(url).path) or "video.mp4"
    return os.path.join(cache_dir, fname)


def _download_one(url: str, dst: str, timeout: int = 60) -> tuple[str, str | None]:
    """Download ``url`` to ``dst``. Returns (dst, error_msg)."""
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return dst, None
    tmp = dst + ".part"
    try:
        import requests
        with requests.get(url, stream=True, timeout=timeout) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 18):
                    if chunk:
                        f.write(chunk)
        os.replace(tmp, dst)
        return dst, None
    except Exception as e:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        return dst, f"{type(e).__name__}: {e}"


def _row_to_example(
    row: dict[str, Any],
    *,
    video_field: str,
    question_field: str,
    answer_field: str,
    video_path_override: str | None = None,
) -> VideoQAExample | None:
    question = row.get(question_field)
    if not question:
        return None
    video = video_path_override if video_path_override is not None else row.get(video_field)
    return VideoQAExample(
        video=video,
        question=str(question),
        answer=row.get(answer_field) or None,
        options=row.get("options") or row.get("choices"),
        meta={k: v for k, v in row.items() if k not in {video_field, question_field, answer_field}},
    )


def build_vqa_dataset(
    *,
    dataset_name: str | None = None,
    dataset_config: str | None = None,
    dataset_split: str = "train",
    jsonl_path: str | None = None,
    video_cache_dir: str | None = None,
    video_field: str = "video",
    question_field: str = "question",
    answer_field: str = "answer",
    limit: int | None = None,
    random_limit: int | None = None,
    random_seed: int = 42,
    download_workers: int = 32,
) -> VideoQADataset:
    """Build a :class:`VideoQADataset` from either a HF repo or a local JSONL.

    Subsetting:
      * ``limit``        — take the FIRST N rows (deterministic, fast).
      * ``random_limit`` — randomly sample N rows (with ``random_seed`` for
                           reproducibility). Useful for small debug subsets
                           that exercise different videos than the head of
                           the file. Wins over ``limit`` if both are set.

    Remote video URLs are batch-downloaded **in parallel** with a tqdm progress
    bar (``download_workers`` threads). If ``video_cache_dir`` is None, videos
    are placed next to the input jsonl in a sibling folder ``videos/``.
    """
    import random
    from tqdm.auto import tqdm

    def _subset(rows: list) -> list:
        if random_limit is not None and random_limit < len(rows):
            rng = random.Random(random_seed)
            return rng.sample(rows, random_limit)
        if limit is not None:
            return rows[:limit]
        return rows

    if jsonl_path is not None:
        rows = list(_load_jsonl(jsonl_path))
        rows = _subset(rows)
        if video_cache_dir is None:
            jsonl_dir = os.path.dirname(os.path.abspath(jsonl_path))
            video_cache_dir = os.path.join(jsonl_dir, "videos")
    elif dataset_name is not None:
        from datasets import load_dataset
        ds = load_dataset(dataset_name, name=dataset_config, split=dataset_split)
        rows = [dict(r) for r in ds]
        rows = _subset(rows)
        if video_cache_dir is None:
            video_cache_dir = "./video_cache"
    else:
        raise ValueError("Either `dataset_name` or `jsonl_path` must be provided.")

    os.makedirs(video_cache_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Pass 1: bucket rows into (already-local) vs (need-download).
    # ------------------------------------------------------------------
    download_jobs: list[tuple[int, str, str]] = []  # (row_idx, url, dst_path)
    local_paths: dict[int, str | None] = {}
    for i, row in enumerate(rows):
        v = row.get(video_field)
        if isinstance(v, str) and v.startswith(("http://", "https://")):
            dst = _local_path_for(v, video_cache_dir)
            download_jobs.append((i, v, dst))
            local_paths[i] = dst
        else:
            local_paths[i] = v if isinstance(v, str) else None

    # ------------------------------------------------------------------
    # Pass 2: parallel download with tqdm.
    # ------------------------------------------------------------------
    pending = [(i, u, d) for (i, u, d) in download_jobs if not (os.path.exists(d) and os.path.getsize(d) > 0)]
    cached = len(download_jobs) - len(pending)
    if cached:
        print(f"[data] {cached} videos already cached in {video_cache_dir}")
    if pending:
        print(f"[data] downloading {len(pending)} videos to {video_cache_dir} (workers={download_workers}) ...")
        from concurrent.futures import ThreadPoolExecutor, as_completed
        n_fail = 0
        with ThreadPoolExecutor(max_workers=download_workers) as pool:
            fut_to_idx = {
                pool.submit(_download_one, url, dst): i
                for (i, url, dst) in pending
            }
            with tqdm(total=len(fut_to_idx), desc="download videos", ncols=100) as bar:
                for fut in as_completed(fut_to_idx):
                    idx = fut_to_idx[fut]
                    _, err = fut.result()
                    if err is not None:
                        n_fail += 1
                        local_paths[idx] = None
                        bar.write(f"[data] FAIL {idx}: {err}")
                    bar.update(1)
        if n_fail:
            print(f"[data] download finished with {n_fail} failures (will be skipped)")

    # ------------------------------------------------------------------
    # Pass 3: build VideoQAExample list (skipping rows whose video missing).
    # ------------------------------------------------------------------
    examples: list[VideoQAExample] = []
    for i, row in enumerate(tqdm(rows, desc="building examples", ncols=100)):
        path = local_paths.get(i)
        if path is None or not os.path.exists(path):
            continue
        ex = _row_to_example(
            row,
            video_field=video_field,
            question_field=question_field,
            answer_field=answer_field,
            video_path_override=path,
        )
        if ex is not None:
            examples.append(ex)

    print(f"[data] built {len(examples)} examples (from {len(rows)} rows)")
    return VideoQADataset(examples)


# ---------------------------------------------------------------------------
# Audio loading (Qwen2.5-Omni uses 16 kHz mono waveforms)
# ---------------------------------------------------------------------------


def load_audio_from_video(
    video_path: str,
    *,
    sample_rate: int = 16000,
    max_seconds: float = 128.0,
    silence_fallback_sec: float = 1.0,
    strict: bool = False,
):
    """Decode the audio track of ``video_path`` into a ``(N,)`` float32 np.ndarray.

    Uses **PyAV** (``import av``) which bundles its own FFmpeg libraries and
    does NOT require a system-level ``ffmpeg`` binary.  The previous librosa
    backend silently fell back to silence on every mp4 because ``audioread``
    needs the ``ffmpeg`` CLI tool.

    The returned waveform is mono, sampled at ``sample_rate`` Hz, and
    **hard-truncated to the first ``max_seconds`` seconds**. This truncation
    is intentional: Qwen2.5-Omni interleaves video and audio tokens per TMRoPE
    chunk, so the audio window must not exceed the video window (= ``max_frames
    / fps`` seconds). If you bump the video window, bump ``max_seconds`` too.

    Failure semantics:
      * ``strict=False`` (default): if the video has no audio track (or
        decoding fails), return ``silence_fallback_sec`` seconds of silence.
        Convenient for training-data prep where a silent placeholder is fine.
      * ``strict=True``: re-raise the underlying error. Required for the vLLM
        Phase A generation path, because Qwen2.5-Omni with
        ``use_audio_in_video=True`` chunks audio against the video timeline
        via TMRoPE. A too-short silence waveform gets dropped at
        ``_get_mm_fields_config`` time (item count = 0) while the
        ``<|AUDIO|>`` prompt placeholder remains, causing vLLM to abort with
        ``Expected 0 prompt placeholders ... found 1``. Skipping the whole
        sample is the correct behaviour here.
    """
    import numpy as np

    try:
        import av  # PyAV — bundled FFmpeg, no system binary needed
    except ImportError as e:  # pragma: no cover
        raise RuntimeError(
            "Loading the audio track requires PyAV: `pip install av`"
        ) from e

    max_samples = int(max_seconds * sample_rate) if max_seconds and max_seconds > 0 else None

    try:
        container = av.open(str(video_path))
        if not container.streams.audio:
            container.close()
            raise ValueError("no audio stream")

        resampler = av.AudioResampler(format="s16", layout="mono", rate=sample_rate)
        chunks: list[np.ndarray] = []
        total_samples = 0
        for frame in container.decode(audio=0):
            for resampled_frame in resampler.resample(frame):
                arr = resampled_frame.to_ndarray().flatten()
                chunks.append(arr)
                total_samples += len(arr)
                if max_samples and total_samples >= max_samples:
                    break
            if max_samples and total_samples >= max_samples:
                break
        container.close()

        if not chunks:
            raise ValueError("decoded zero audio frames")

        wav = np.concatenate(chunks, dtype=np.float32)
        # int16 → float32 normalisation
        wav = wav.astype(np.float32) / 32768.0
        if max_samples:
            wav = wav[:max_samples]
        if wav.size == 0:
            raise ValueError("decoded empty waveform")
        return wav

    except Exception as e:
        if strict:
            # Phase A / vLLM path: propagate so the caller can skip this
            # sample entirely (silence fallback is not safe with
            # use_audio_in_video=True + TMRoPE chunking).
            raise
        logger.warning(
            "[load_audio_from_video] Failed to decode audio from %s (%s: %s); "
            "returning %.1fs silence.",
            video_path, type(e).__name__, e, silence_fallback_sec,
        )
        n = int(max(silence_fallback_sec, 0.1) * sample_rate)
        return np.zeros(n, dtype=np.float32)
