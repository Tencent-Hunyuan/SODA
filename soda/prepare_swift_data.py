"""Offline Phase A pipeline -> ms-swift OPSD dataset format.

Runs the 4-step generation pipeline (student caption -> questions -> teacher
QA -> teacher revision) using vLLM, and emits a JSONL where every row is a
training example for ms-swift's GKDTrainer in OPSD self-distillation mode.

Output schema (per line)
------------------------
{
  "messages": [
    {"role": "user",      "content": "<video> + caption_prompt"},
    {"role": "assistant", "content": "<teacher_caption (revised)>"}
  ],
  "teacher_prompt": "<revision_context with student_caption + Q&A>",
  "videos": ["./videos/.../xxx.mp4"]
}

ms-swift will:
  - Use `messages` for student forward (caption_prompt -> teacher_caption)
  - Replace last user message with `teacher_prompt` for teacher forward
    (revision_context -> teacher_caption, same response)
  - Compute KL/JSD between student/teacher logits on caption tokens
  - Audio inside video is auto-extracted via USE_AUDIO_IN_VIDEO=1 env var

Execution model
---------------
One launcher process per node. The default vllm_dp backend spawns one
vLLM engine with tensor_parallel_size=1 per GPU. Each worker processes its
assigned videos; the launcher merges results in input order. Invoke this
module directly rather than wrapping the generation launcher in torchrun.

Usage
-----
    python -m soda.prepare_swift_data \\
        --model /path/to/Qwen2_5-Omni-7B \\
        --jsonl ./data/train.jsonl \\
        --output ./outputs/round_0/train_data.jsonl
"""

from __future__ import annotations

# Compat: transformers >= 5.x removed `all_special_tokens_extended`;
# patch before any vLLM import touches the tokenizer.
def _patch_tokenizer_compat():
    try:
        from transformers import PreTrainedTokenizerBase as _Base
        if not hasattr(_Base, "all_special_tokens_extended"):
            @property
            def _aste(self):
                return self.all_special_tokens
            _Base.all_special_tokens_extended = _aste
    except Exception:
        pass
_patch_tokenizer_compat()
del _patch_tokenizer_compat


def _patch_qwen2vl_image_processor_compat():
    """Make ``Qwen2VLImageProcessor[Fast].min_pixels/max_pixels`` writable.

    transformers ~4.57 ships these as read-only properties, but the base
    ``__init__`` still does ``setattr(self, key, value)`` for every kwarg,
    causing ``AttributeError: property … has no setter``. Replace the
    property with a (getter + setter) version that stashes writes in
    ``self.__dict__``. Idempotent.
    """
    def _make_prop(attr_name, fallback_keys):
        def _getter(self):
            if attr_name in self.__dict__:
                return self.__dict__[attr_name]
            size = getattr(self, "size", {}) or {}
            for k in fallback_keys:
                if k in size:
                    return size[k]
            return None

        def _setter(self, value):
            self.__dict__[attr_name] = value

        return property(_getter, _setter)

    def _patch(cls):
        if getattr(cls, "_min_max_pixels_patched_v2", False):
            return
        cls.min_pixels = _make_prop("min_pixels", ("min_pixels", "shortest_edge"))
        cls.max_pixels = _make_prop("max_pixels", ("max_pixels", "longest_edge"))
        cls._min_max_pixels_patched_v2 = True

    try:
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
            Qwen2VLImageProcessor,
        )
        _patch(Qwen2VLImageProcessor)
    except ImportError:
        pass

    try:
        from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import (
            Qwen2VLImageProcessorFast,
        )
        _patch(Qwen2VLImageProcessorFast)
    except ImportError:
        pass


_patch_qwen2vl_image_processor_compat()
del _patch_qwen2vl_image_processor_compat


import argparse
import json
import logging
import os
import time

from .config import DEFAULT_AUDIO_MAX_SECONDS, DEFAULT_PHASE_A_MAX_NEW_TOKENS, SODAConfig
from .data import (
    CAPTION_INSTRUCTION,
    REVISION_PROMPT,
    VideoQADataset,
    build_vqa_dataset,
)
from .qgen import generate_questions_from_caption

logger = logging.getLogger(__name__)

_NOISY_LOGGERS = (
    "qwen_omni_utils",
    "torchvision",
    "av",
    "vllm",
)


def _configure_logging(log_level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.ERROR)


def _format_qa_results(questions: list[str], teacher_answers: str) -> str:
    """Format Q + teacher_answers for the revision prompt context."""
    t_lines = [l.strip() for l in teacher_answers.strip().split("\n") if l.strip()]
    results = []
    for i, q in enumerate(questions):
        t_ans = t_lines[i] if i < len(t_lines) else "(no answer)"
        results.append(f"Q{i+1}: {q}\n  Answer: {t_ans}")
    return "\n".join(results)


# ---------------------------------------------------------------------------
# Self-consistency: parse N independent QA samples → per-question majority vote
#
# Design note: we deliberately do NOT use a Chain-of-Thought "observe first,
# then answer" prompt. Two reasons:
#   1. Forcing the model to anchor on a written observation collapses sample
#      variance — but variance is the signal we use to detect "the model
#      itself is uncertain". CoT and self-consistency fight each other.
#   2. The observation step duplicates the work the student already did
#      (write a video description) without adding any new information channel.
#
# Instead each of N samples gets the SAME plain Q&A prompt with explicit
# permission to answer "不确定". Disagreement across samples → low agreement
# → question gets filtered out by the voting step. This makes uncertainty
# *observable* rather than masked by CoT anchoring.
# ---------------------------------------------------------------------------

def _extract_answers(raw: str) -> list[str]:
    """Parse a single teacher_qa sample into a list of per-question answers.

    Expected format: one ``Q<n>: <answer>`` per line. Robust to extra blank
    lines or surrounding noise; ignores anything that isn't a ``Q<n>:`` line.
    Returns answers indexed by question number Q1, Q2, ... with "" filling
    any gap so downstream voting stays aligned by question slot.
    """
    import re as _re
    if not raw:
        return []
    qre = _re.compile(r"^\s*Q\s*(\d+)\s*[:：]\s*(.*?)\s*$", _re.M)
    by_idx: dict[int, str] = {}
    for mm in qre.finditer(raw):
        try:
            qi = int(mm.group(1))
        except ValueError:
            continue
        by_idx.setdefault(qi, mm.group(2).strip())
    if not by_idx:
        return []
    max_q = max(by_idx.keys())
    return [by_idx.get(i + 1, "") for i in range(max_q)]


def _normalize_answer(s: str) -> str:
    """Normalize an answer for vote-equality comparison.

    Critical for voting: when the prompt allows ``"4 个 (左 2 右 2)"`` style
    answers, the **core** of the answer (``"4 个"``) is what should be voted
    on — the parenthetical justification varies per sample even when the
    underlying answer agrees.

    Pipeline:
      1. Strip parenthetical content (both Chinese ``（…）`` and ASCII ``(…)``)
         that follows the core answer. Anything BEFORE the first opening
         paren is the "core"; anything after gets dropped.
      2. Lowercase + collapse whitespace.
      3. Strip surrounding punctuation.
      4. Canonicalize "uncertain" phrasings to a single bucket so all
         "不确定 (X)" variants vote together.
    """
    import re as _re
    if not s:
        return ""
    # Drop trailing parenthetical justification (Chinese / ASCII parens).
    # Match the FIRST opening paren and discard everything from there on,
    # so "4 个 (左 2 右 2)" → "4 个".
    t = _re.split(r"[（(]", s, maxsplit=1)[0]
    t = t.strip().lower()
    t = _re.sub(r"\s+", " ", t)
    t = t.strip("。.，,；;：:!?！？\"'")
    uncertain_markers = (
        "不确定", "无法判断", "看不清", "听不清",
        "uncertain", "unknown", "not sure", "cannot tell",
    )
    if any(m in t for m in uncertain_markers):
        return "uncertain"
    return t


def _vote_one_question(candidates: list[str]) -> tuple[str, float]:
    """Return (winning_answer_normalized, agreement_score in [0,1]).

    agreement_score = (count of top group) / len(candidates).
    Empty / uncertain answers vote for the "uncertain" bucket.
    """
    if not candidates:
        return "uncertain", 0.0
    buckets: dict[str, list[str]] = {}
    for c in candidates:
        norm = _normalize_answer(c) or "uncertain"
        buckets.setdefault(norm, []).append(c.strip())
    # Pick the largest bucket; ties broken by first-seen order.
    top_key, top_list = max(buckets.items(), key=lambda kv: len(kv[1]))
    # Use a representative un-normalized answer from the winning bucket
    # so the revision prompt sees natural-language phrasing (not lowercased).
    rep = top_list[0] if top_list else top_key
    return rep, len(top_list) / len(candidates)


def vote_teacher_qa(
    raw_samples: list[list[str] | None],
    questions_per_example: list[list[str]],
    *,
    min_agreement: float = 0.6,
    drop_uncertain: bool = True,
    modalities_per_example: list[list[str]] | None = None,
    dims_per_example: list[list[str]] | None = None,
    force_skip_dims_per_example: list[set[str]] | None = None,
) -> tuple[list[str], list[dict]]:
    """Aggregate N CoT-QA samples per video into a single verified QA block.

    Args:
        raw_samples: per-video list of N raw teacher_qa completions
            (each a multi-line CoT output containing [观察] + [答案] sections).
            ``None`` for failed-decode videos.
        questions_per_example: questions list per video, aligned with
            ``raw_samples``.
        min_agreement: drop any question whose top vote share is below this
            fraction (e.g. 0.6 = at least 3/5 samples agree).
        drop_uncertain: if True, also drop questions whose winning bucket is
            "uncertain". Always recommended.
        dims_per_example: optional per-question dim labels (e.g.
            "audio_event"). If provided, each per-question audit dict gets a
            ``"dim"`` key — used by Video-QA-stream re-asking to identify
            low-confidence dims for video-grounded re-ask.
        force_skip_dims_per_example: optional per-video set of dims that
            QGen flagged as "caption has no info for this dim". Any
            question whose dim is in this set is force-dropped (kept=False,
            agreement=0.0) regardless of teacher voting outcome — its
            caption-grounded question is by construction generic, so we
            do not want it polluting the revision prompt and we want it
            re-asked from the video downstream.

    Returns:
        (qa_blocks, vote_audits)
          qa_blocks[i]    : formatted "Q1: ...\n  Answer: ..." string to pass
                            to the revision prompt. Empty string if no
                            question survived voting.
          vote_audits[i]  : dict with per-question voting metadata for the
                            audit log:
            {
              "n_samples":          int,
              "n_questions":        int,
              "n_kept":             int,
              "questions": [
                 {"q": "...", "dim": "...", "candidates": [...],
                  "winner": "...", "agreement": 0.8, "kept": True},
                 ...
              ],
            }
    """
    qa_blocks: list[str] = []
    vote_audits: list[dict] = []
    if modalities_per_example is None:
        modalities_per_example = [
            [""] * len(qs) for qs in questions_per_example
        ]
    if dims_per_example is None:
        dims_per_example = [
            [""] * len(qs) for qs in questions_per_example
        ]
    if force_skip_dims_per_example is None:
        force_skip_dims_per_example = [set() for _ in questions_per_example]
    for samples, questions, modalities, dims, skip_dims in zip(
        raw_samples, questions_per_example,
        modalities_per_example, dims_per_example,
        force_skip_dims_per_example,
    ):
        if not samples:
            qa_blocks.append("")
            vote_audits.append({
                "n_samples": 0, "n_questions": len(questions),
                "n_kept": 0, "n_kept_visual": 0, "n_kept_audio": 0,
                "n_total_visual": sum(1 for m in modalities if m == "visual"),
                "n_total_audio": sum(1 for m in modalities if m == "audio"),
                "questions": [],
            })
            continue
        # Parse each sample into a list of per-question answers.
        per_sample_answers: list[list[str]] = []
        for s in samples:
            per_sample_answers.append(_extract_answers(s or ""))
        # For each question slot, gather candidates across samples and vote.
        kept_lines: list[str] = []
        q_audits: list[dict] = []
        n_kept_visual = 0
        n_kept_audio = 0
        n_total_visual = 0
        n_total_audio = 0
        for qi, q in enumerate(questions):
            modality = modalities[qi] if qi < len(modalities) else ""
            dim = dims[qi] if qi < len(dims) else ""
            if modality == "visual":
                n_total_visual += 1
            elif modality == "audio":
                n_total_audio += 1
            candidates = [
                ans[qi] for ans in per_sample_answers
                if qi < len(ans) and ans[qi]
            ]
            winner, agreement = _vote_one_question(candidates)
            norm_winner = _normalize_answer(winner)
            # QGen flagged this dim as "caption has no info" — force-drop
            # the (generic) caption-grounded QA so it neither pollutes the
            # revision prompt nor escapes pivot re-asking.
            force_skip = bool(dim) and dim in skip_dims
            if force_skip:
                keep = False
                agreement_recorded = 0.0
            else:
                keep = (
                    agreement >= float(min_agreement)
                    and (not drop_uncertain or norm_winner != "uncertain")
                    and bool(winner.strip())
                )
                agreement_recorded = agreement
            q_audits.append({
                "q": q,
                "dim": dim,
                "modality": modality,
                "candidates": candidates,
                "winner": winner,
                "agreement": round(agreement_recorded, 3),
                "kept": keep,
                "force_skip_no_caption": force_skip,
            })
            if keep:
                kept_lines.append(
                    f"Q{qi+1}: {q}\n  Answer: {winner}"
                )
                if modality == "visual":
                    n_kept_visual += 1
                elif modality == "audio":
                    n_kept_audio += 1
        qa_blocks.append("\n".join(kept_lines))
        vote_audits.append({
            "n_samples": len(samples),
            "n_questions": len(questions),
            "n_kept": len(kept_lines),
            "n_kept_visual": n_kept_visual,
            "n_kept_audio": n_kept_audio,
            "n_total_visual": n_total_visual,
            "n_total_audio": n_total_audio,
            "questions": q_audits,
        })
    return qa_blocks, vote_audits


def _parse_qgen_outputs(
    raw_texts: list[str],
    num_questions: int,
) -> tuple[list[list[str]], list[set[str]]]:
    """Parse model-based QGen outputs into per-video question lists.

    Returns:
        (questions, skip_dims)
          questions[i] : exactly ``num_questions`` real questions per video.
                         When the model emitted ``SKIP_NOT_IN_CAPTION`` for a
                         dim (signalling the caption has no info for it),
                         that slot is filled with a template question so the
                         downstream length contract is preserved, but the
                         dim is recorded in ``skip_dims[i]`` for pivot
                         re-asking.
          skip_dims[i] : set of dimension names that the model marked as
                         "not covered by caption". These are routed to
                         Video-QA-stream re-asking.
    """
    import re

    from .qgen import (
        _AUDIO_DIMS, _QGEN_DIMENSIONS, _QGEN_SKIP_TOKEN,
        _TEMPLATES, _target_dim_sequence,
    )

    valid_dims = set(_QGEN_DIMENSIONS)
    yesno_starts = (
        "is ", "are ", "was ", "were ", "do ", "does ", "did ",
        "can ", "could ", "will ", "would ", "should ", "has ",
        "have ", "had ", "am ",
    )
    target_dims = _target_dim_sequence(num_questions)

    results: list[list[str]] = []
    skip_dims: list[set[str]] = []
    for text in raw_texts:
        # First pass: collect (dim, question) pairs preserving model order
        # so we can recover both real Qs and SKIP markers.
        parsed_pairs: list[tuple[str, str]] = []
        seen_q: set[str] = set()
        skipped: set[str] = set()
        for line in text.strip().split("\n"):
            line = line.strip()
            if not line:
                continue
            m = re.match(r"\[(\w+)\]\s*(.+)", line)
            if not m:
                continue
            dim = m.group(1).lower()
            q = m.group(2).strip()
            if dim not in valid_dims or not q.endswith("?"):
                continue
            # SKIP marker: caption has zero info for this dim. Record it
            # for pivot re-asking and DO NOT keep this as a real question.
            if q.rstrip("?").strip().upper() == _QGEN_SKIP_TOKEN:
                skipped.add(dim)
                continue
            # Audio dims allow yes/no presence-gated form by design;
            # reject yes/no only for non-audio dims.
            if dim not in _AUDIO_DIMS and q.lower().startswith(yesno_starts):
                continue
            key = q.lower()
            if key in seen_q:
                continue
            seen_q.add(key)
            parsed_pairs.append((dim, q))

        parsed: list[str] = [q for _, q in parsed_pairs[:num_questions]]

        # Pad short outputs with templates. Templates filling an
        # already-skipped dim slot still count toward the skip set, since
        # the real intent is "this dim should go through pivot".
        if len(parsed) < num_questions:
            needed = num_questions - len(parsed)
            # Pad with the canonical target_dims tail to keep dim coverage
            # semantically aligned with what `dims` will report upstream.
            pad_dims = target_dims[len(parsed):len(parsed) + needed]
            for d in pad_dims:
                tpl = _TEMPLATES[d][0]
                parsed.append(tpl.replace("{noun}", "the main subject"))
                # If the model never produced a real question for this dim,
                # mark it for pivot re-asking too — the template is generic
                # by definition.
                if d not in {pd for pd, _ in parsed_pairs}:
                    skipped.add(d)

        results.append(parsed[:num_questions])
        skip_dims.append(skipped)
    return results, skip_dims


def _build_caption_prompt(_video_path: str) -> str:
    return CAPTION_INSTRUCTION


def _build_revision_prompt(student_caption: str, qa_results: str) -> str:
    return REVISION_PROMPT.format(
        student_caption=student_caption.strip(),
        qa_results=qa_results.strip(),
    )


def _build_cfg_from_args(args: argparse.Namespace) -> SODAConfig:
    """Build a SODAConfig directly from CLI args (no YAML)."""
    cfg = SODAConfig()

    cfg.backbone.model_name_or_path = args.model
    cfg.backbone.dtype = "bfloat16"
    cfg.backbone.trust_remote_code = True

    cfg.lora.r = args.lora_rank

    cfg.data.jsonl_path = args.jsonl
    cfg.data.video_field = args.video_field
    cfg.data.question_field = args.question_field
    cfg.data.answer_field = args.answer_field
    cfg.data.video_cache_dir = args.video_cache_dir
    cfg.data.fps = args.fps
    cfg.data.max_pixels = args.max_pixels
    cfg.data.max_frames = args.max_frames
    cfg.data.max_caption_tokens = args.max_caption_tokens
    cfg.data.use_audio_in_video = args.use_audio
    cfg.data.audio_sample_rate = args.audio_sample_rate
    cfg.data.audio_max_seconds = args.audio_max_seconds
    cfg.data.audio_silence_fallback_sec = args.audio_silence_sec

    cfg.decoupled.caption_do_sample = args.caption_do_sample
    cfg.decoupled.caption_temperature = args.caption_temperature
    cfg.decoupled.caption_min_tokens = args.caption_min_tokens
    cfg.decoupled.teacher_max_tokens = args.teacher_max_tokens
    cfg.decoupled.teacher_qa_max_tokens = args.teacher_qa_max_tokens
    cfg.decoupled.questions_per_video = args.questions_per_video
    cfg.decoupled.use_model_qgen = args.use_model_qgen
    cfg.decoupled.qgen_max_new_tokens = args.qgen_max_new_tokens
    cfg.decoupled.vllm_lora_path = args.lora_path
    cfg.decoupled.vllm_max_model_len = args.vllm_max_model_len
    cfg.decoupled.vllm_max_num_seqs = args.vllm_max_num_seqs
    cfg.decoupled.vllm_gpu_memory_utilization = args.vllm_gpu_mem
    cfg.decoupled.prep_threads = int(args.prep_threads)

    # Self-consistency voting + asymmetric (high-budget) teacher view.
    cfg.decoupled.teacher_qa_n_samples = int(args.teacher_qa_n_samples)
    cfg.decoupled.independent_qa_votes = args.independent_qa_votes
    cfg.decoupled.teacher_qa_temperature = float(args.teacher_qa_temperature)
    cfg.decoupled.teacher_qa_top_p = float(args.teacher_qa_top_p)
    cfg.decoupled.teacher_qa_min_agreement = float(args.teacher_qa_min_agreement)
    # Dual-stream auditing (Caption QA stream + Video QA stream).
    cfg.decoupled.qgen_mode = str(args.qgen_mode)
    cfg.decoupled.qgen_pivot_agreement = float(args.qgen_pivot_agreement)
    cfg.decoupled.qgen_pivot_max_dims = int(args.qgen_pivot_max_dims)
    # NOTE: 0 means "inherit from student" → store as None so backend uses
    # its own defaults.  String "0" is truthy in Python, so we must convert
    # to number first before checking.
    _tmp = int(args.teacher_max_pixels) if args.teacher_max_pixels else 0
    cfg.decoupled.teacher_max_pixels = _tmp if _tmp > 0 else None
    _tmp_f = float(args.teacher_fps) if args.teacher_fps else 0.0
    cfg.decoupled.teacher_fps = _tmp_f if _tmp_f > 0 else None
    _tmp_f = float(args.teacher_audio_max_seconds) if args.teacher_audio_max_seconds else 0.0
    cfg.decoupled.teacher_audio_max_seconds = _tmp_f if _tmp_f > 0 else None
    _tmp = int(args.teacher_revision_max_pixels) if args.teacher_revision_max_pixels else 0
    cfg.decoupled.teacher_revision_max_pixels = _tmp if _tmp > 0 else None
    _tmp_f = float(args.teacher_revision_fps) if args.teacher_revision_fps else 0.0
    cfg.decoupled.teacher_revision_fps = _tmp_f if _tmp_f > 0 else None
    _tmp_f = float(args.teacher_revision_audio_max_seconds) if args.teacher_revision_audio_max_seconds else 0.0
    cfg.decoupled.teacher_revision_audio_max_seconds = _tmp_f if _tmp_f > 0 else None

    return cfg


def _make_generator(cfg: SODAConfig, backend: str, num_gpus: int = 8):
    """Factory: create the appropriate generator backend.

    Available backends:
      * ``vllm``    — single-process ``LLM(TP=N)``. Constraint: TP must divide
                       the model's attention head count. Qwen2.5-Omni 7B has
                       28 heads, so valid TP ∈ {1,2,4,7,14,28}; TP=8 fails.
      * ``vllm_dp`` — multi-process: one ``LLM(TP=1)`` per GPU. Recommended
                       for Qwen2.5-Omni since TP=8 is not allowed and DP via
                       single-process LLM is not supported either.
      * ``hf``      — native transformers ``model.generate()``, multi-process
                       data parallel. Slowest, most compatible.
    """
    if backend == "vllm":
        from .vllm_backend import VLLMGenerator
        return VLLMGenerator(cfg)
    elif backend == "vllm_dp":
        from .vllm_dp_backend import VLLMDPGenerator
        return VLLMDPGenerator(
            cfg, num_gpus=num_gpus,
            prep_threads=int(getattr(cfg.decoupled, "prep_threads", 4)),
        )
    elif backend == "hf":
        from .hf_backend import HFGenerator
        return HFGenerator(cfg, num_gpus=num_gpus)
    else:
        raise ValueError(
            f"Unknown backend: {backend!r}. Choose 'vllm', 'vllm_dp', or 'hf'."
        )


def _output_quality_ok(text: str, min_chars: int = 50) -> bool:
    """Return False if ``text`` is degenerate (repetition loops, garbage, etc.).

    Catches patterns observed in prior runs where the model collapsed
    into token-repetition (e.g. ``!!!!``, `` `% `% `%``, `` ... ... ...``) or
    produced incoherent multilingual garbage.
    """
    if len(text) < min_chars:
        return False

    # 1) Detect outputs that start with repeated exclamation marks.
    stripped = text.lstrip()
    if stripped[:20].count("!") > 3:
        return False

    # 2) Detect repeated n-gram flooding: if any 3-6 char pattern repeats
    #    excessively in a 1000-char window, the output is degenerate.
    #    Use length >= 3 to avoid false positives on common bigrams ("e ", "的").
    for pattern_len in (3, 4, 5, 6):
        if len(text) < pattern_len * 10:
            continue
        mid = len(text) // 2
        window = text[max(0, mid - 500): mid + 500]
        threshold = 50 if pattern_len == 3 else 30
        for start in range(0, min(80, len(window) - pattern_len)):
            pat = window[start: start + pattern_len]
            if pat.strip() == "":
                continue
            if window.count(pat) > threshold:
                return False

    # 3) Structural check: English prose paragraph. Reject if it looks like
    #    JSON or is too short word-wise.
    body = text.strip()
    if body.startswith("{") or body.startswith("["):
        return False
    word_count = len(body.split())
    if word_count < 15:
        return False

    return True


def _normalize_for_diff(s: str) -> str:
    """Normalize a caption before comparing student vs teacher revisions.

    - Strip markdown fences ```json ... ```
    - Collapse whitespace
    """
    import re as _re
    body = s.strip()
    if body.startswith("```"):
        body = _re.sub(r"^```(?:json)?\s*", "", body)
    if body.endswith("```"):
        body = _re.sub(r"\s*```$", "", body)
    return _re.sub(r"\s+", " ", body).strip()


def _revision_metrics(sc: str, tc: str) -> dict:
    """Quantify how much the teacher revised the student caption.

    Returns dict with:
      revised:          bool — whether normalized teacher != normalized student
      identical:        bool — exact match after normalization
      char_diff_ratio:  float in [0,1] — Levenshtein dist / max(len)
      len_delta:        int — len(tc_norm) - len(sc_norm)
      common_prefix:    int — chars shared at start
      common_suffix:    int — chars shared at end
    """
    sc_n = _normalize_for_diff(sc)
    tc_n = _normalize_for_diff(tc)
    if sc_n == tc_n:
        return {
            "revised": False, "identical": True,
            "char_diff_ratio": 0.0, "len_delta": 0,
            "common_prefix": len(sc_n), "common_suffix": len(sc_n),
        }
    # Cheap edit-distance: SequenceMatcher works for ratio without needing a deps.
    from difflib import SequenceMatcher
    sm = SequenceMatcher(a=sc_n, b=tc_n, autojunk=False)
    # ratio() ~ 2*matches/(len_a+len_b); diff ratio ~ 1 - ratio
    diff = 1.0 - sm.ratio()
    # Common prefix/suffix length
    cp = 0
    for a, b in zip(sc_n, tc_n):
        if a != b:
            break
        cp += 1
    cs = 0
    for a, b in zip(reversed(sc_n), reversed(tc_n)):
        if a != b:
            break
        cs += 1
    return {
        "revised": True,
        "identical": False,
        "char_diff_ratio": round(diff, 4),
        "len_delta": len(tc_n) - len(sc_n),
        "common_prefix": cp,
        "common_suffix": cs,
    }


def run_pipeline(
    cfg: SODAConfig,
    dataset: VideoQADataset,
    output_path: str,
    backend: str = "vllm_dp",
    num_gpus: int = 8,
) -> None:
    """Run the 4-step pipeline in a single process."""
    dcfg = cfg.decoupled
    data_cfg = cfg.data

    n = len(dataset)
    examples = [dataset[i] for i in range(n)]
    logger.info("[PrepareSwift] %s backend pipeline over %d examples ...", backend.upper(), n)

    def _filter_by(primary, *aligned):
        keep = [i for i, p in enumerate(primary) if p is not None]
        out = [[lst[i] for i in keep] for lst in (primary, *aligned)]
        return keep, out

    gen = _make_generator(cfg, backend=backend, num_gpus=num_gpus)
    try:
        t0 = time.time()
        logger.info("[Step 1/4] student captions ...")
        student_caps_raw = gen.generate_captions(
            examples,
            max_tokens=data_cfg.max_caption_tokens,
            min_tokens=dcfg.caption_min_tokens,
            do_sample=dcfg.caption_do_sample,
            temperature=dcfg.caption_temperature,
        )
        n_bad = sum(1 for c in student_caps_raw if c is None)
        logger.info(
            "[Step 1/4] done in %.1fs (kept=%d, skipped=%d)",
            time.time() - t0, len(examples) - n_bad, n_bad,
        )
        _, (student_caps, examples) = _filter_by(student_caps_raw, examples)
        if not examples:
            logger.error("[PrepareSwift] All videos failed to decode; nothing to write.")
            return

        t0 = time.time()
        logger.info("[Step 2/4] questions on %d remaining examples ...", len(examples))
        questions: list[list[str]] = []
        # modalities[i][j] = "visual" or "audio" — used for per-modality
        # voting stats and revision-prompt balancing.
        modalities: list[list[str]] = []
        # dims[i][j] = the taxonomy dim string (e.g. "audio_event") for the
        # j-th question of the i-th video. Used by the Video QA stream
        # re-asking pass to identify low-confidence dims.
        dims: list[list[str]] = []
        # Per-video set of dimensions that QGen marked as "caption has no
        # info for this dim" (or that fell through to a generic template).
        # These are routed to Video-QA-stream re-asking even if the
        # caption-grounded vote happened to come back high-agreement on
        # the generic template question (which would otherwise be a
        # silently low-quality QA).
        skip_dims_per_ex: list[set[str]] = []
        if dcfg.use_model_qgen:
            from .qgen import _target_dim_sequence, modality_of_dim  # noqa: PLC0415
            target_dims = _target_dim_sequence(dcfg.questions_per_video)
            mod_seq = [modality_of_dim(d) for d in target_dims]
            raw_texts = gen.generate_questions(
                student_caps,
                num_questions=dcfg.questions_per_video,
                max_tokens=dcfg.qgen_max_new_tokens,
            )
            questions, skip_dims_per_ex = _parse_qgen_outputs(
                raw_texts, dcfg.questions_per_video,
            )
            # Model-based qgen returns exactly questions_per_video items per
            # video in the deterministic dim sequence, so modalities align.
            modalities = [list(mod_seq) for _ in questions]
            dims = [list(target_dims) for _ in questions]
            n_skip_total = sum(len(s) for s in skip_dims_per_ex)
            n_skip_videos = sum(1 for s in skip_dims_per_ex if s)
            if n_skip_total > 0:
                logger.info(
                    "[Step 2/4] caption-coverage gate: %d videos flagged "
                    "%d dims as 'not in caption' -> will be routed to pivot "
                    "re-asking.",
                    n_skip_videos, n_skip_total,
                )
        else:
            from .qgen import modality_of_dim  # noqa: PLC0415
            for i, cap in enumerate(student_caps):
                qs = generate_questions_from_caption(
                    cap,
                    num_questions=dcfg.questions_per_video,
                    seed=i,
                )
                questions.append([qd["question"] for qd in qs])
                modalities.append([
                    modality_of_dim(qd.get("dimension", "")) for qd in qs
                ])
                dims.append([qd.get("dimension", "") for qd in qs])
                skip_dims_per_ex.append(set())
        logger.info("[Step 2/4] done in %.1fs", time.time() - t0)

        t0 = time.time()
        # ----- Step 3: teacher QA (with optional self-consistency + asymmetric) -----
        teacher_n = max(1, int(getattr(dcfg, "teacher_qa_n_samples", 1)))
        teacher_temp = float(getattr(dcfg, "teacher_qa_temperature", 0.7))
        teacher_top_p = float(getattr(dcfg, "teacher_qa_top_p", 0.95))
        min_agreement = float(getattr(dcfg, "teacher_qa_min_agreement", 0.6))
        teacher_qa_max_pixels = getattr(dcfg, "teacher_max_pixels", None)
        teacher_qa_fps = getattr(dcfg, "teacher_fps", None)
        teacher_qa_audio_sec = getattr(dcfg, "teacher_audio_max_seconds", None)

        if teacher_n > 1:
            logger.info(
                "[Step 3/4] teacher QA (CoT, self-consistency n=%d, T=%.2f, "
                "min_agreement=%.2f) ...", teacher_n, teacher_temp, min_agreement,
            )
        else:
            logger.info("[Step 3/4] teacher QA (CoT, greedy) ...")

        ref_answers_raw = gen.generate_teacher_qa(
            examples, questions,
            max_tokens=dcfg.teacher_qa_max_tokens,
            n_samples=teacher_n,
            temperature=teacher_temp,
            top_p=teacher_top_p,
            max_pixels=teacher_qa_max_pixels,
            fps=teacher_qa_fps,
            audio_max_seconds=teacher_qa_audio_sec,
        )
        n_bad = sum(1 for a in ref_answers_raw if a is None)
        logger.info(
            "[Step 3/4] done in %.1fs (kept=%d, skipped=%d)",
            time.time() - t0, len(examples) - n_bad, n_bad,
        )
        _, (ref_answers, examples, student_caps, questions, modalities, dims) = _filter_by(
            ref_answers_raw, examples, student_caps, questions, modalities, dims,
        )
        if not examples:
            logger.error("[PrepareSwift] No examples survived Step 3; nothing to write.")
            return

        # ----- Step 3.5: self-consistency voting (when n_samples > 1) -----
        # qa_results[i] is what gets formatted into the revision prompt;
        # qa_vote_audit[i] holds the per-question voting metadata for audit.
        if teacher_n > 1:
            qa_results, qa_vote_audit = vote_teacher_qa(
                ref_answers, questions,
                min_agreement=min_agreement,
                drop_uncertain=True,
                modalities_per_example=modalities,
                dims_per_example=dims,
                force_skip_dims_per_example=skip_dims_per_ex,
            )
            n_kept_total = sum(a["n_kept"] for a in qa_vote_audit)
            n_q_total = sum(a["n_questions"] for a in qa_vote_audit)
            n_kept_v = sum(a["n_kept_visual"] for a in qa_vote_audit)
            n_total_v = sum(a["n_total_visual"] for a in qa_vote_audit)
            n_kept_a = sum(a["n_kept_audio"] for a in qa_vote_audit)
            n_total_a = sum(a["n_total_audio"] for a in qa_vote_audit)
            keep_pct = 100.0 * n_kept_total / max(1, n_q_total)
            v_pct = 100.0 * n_kept_v / max(1, n_total_v)
            a_pct = 100.0 * n_kept_a / max(1, n_total_a)
            logger.info(
                "[Step 3.5] self-consistency: kept %d/%d (%.1f%%) questions "
                "across %d videos (min_agreement=%.2f).",
                n_kept_total, n_q_total, keep_pct, len(qa_vote_audit),
                min_agreement,
            )
            logger.info(
                "[Step 3.5]   visual: %d/%d (%.1f%%)  |  audio: %d/%d (%.1f%%)",
                n_kept_v, n_total_v, v_pct, n_kept_a, n_total_a, a_pct,
            )
        else:
            # Greedy single-pass: ref_answers is list[str]. Parse and format.
            qa_results = []
            qa_vote_audit = []
            for qs, raw_ans, mods, ds in zip(questions, ref_answers, modalities, dims):
                answers = _extract_answers(raw_ans or "")
                while len(answers) < len(qs):
                    answers.append("")
                formatted = _format_qa_results(qs, "\n".join(answers))
                qa_results.append(formatted)
                n_kept_v = sum(
                    1 for a, m in zip(answers[:len(qs)], mods)
                    if a and m == "visual"
                )
                n_kept_a = sum(
                    1 for a, m in zip(answers[:len(qs)], mods)
                    if a and m == "audio"
                )
                qa_vote_audit.append({
                    "n_samples": 1,
                    "n_questions": len(qs),
                    "n_kept": sum(1 for a in answers[:len(qs)] if a),
                    "n_kept_visual": n_kept_v,
                    "n_kept_audio": n_kept_a,
                    "n_total_visual": sum(1 for m in mods if m == "visual"),
                    "n_total_audio": sum(1 for m in mods if m == "audio"),
                    "questions": [
                        {"q": q, "dim": d, "modality": m, "candidates": [a],
                         "winner": a, "agreement": 1.0, "kept": bool(a)}
                        for q, d, m, a in zip(qs, ds, mods, answers[:len(qs)])
                    ],
                })

        # ----- Step 3.6: pivot re-asking (Video QA stream) -----
        # For each video, find the dims whose caption-grounded vote was
        # below the pivot threshold (low agreement / dropped). Run a SECOND
        # QGen pass that lets the model SEE the video, generate fresh
        # video-grounded questions for those dims (avoiding semantic
        # duplicates with the caption-grounded ones), have the teacher
        # answer them with self-consistency, and vote again. The kept
        # answers are appended to ``qa_results`` so the revision prompt
        # gets BOTH caption-grounded (precision) and video-grounded
        # (recall) ground-truth Q&A.
        qgen_mode = str(getattr(dcfg, "qgen_mode", "both")).lower()
        pivot_thresh = float(getattr(dcfg, "qgen_pivot_agreement", 0.6))
        pivot_max_dims = int(getattr(dcfg, "qgen_pivot_max_dims", 8))
        if qgen_mode in ("both", "video") and teacher_n > 1:
            t0 = time.time()
            # Build per-video list of low-confidence dims and the original
            # caption questions to use as a negative prompt.
            unreliable_dims_per_ex: list[list[str]] = []
            avoid_qs_per_ex: list[list[str]] = []
            for ex_idx, audit in enumerate(qa_vote_audit):
                bad_dims: list[str] = []
                seen_dims: set = set()
                # (a) Dims explicitly flagged by QGen as "not in caption".
                # These bypass the agreement check entirely — the caption
                # never gave the model anything to ground a question on,
                # so the caption-grounded QA is by construction low-value
                # even if the teacher happened to vote consistently on
                # the generic template question.
                if ex_idx < len(skip_dims_per_ex):
                    for d in skip_dims_per_ex[ex_idx]:
                        if d and d not in seen_dims:
                            bad_dims.append(d)
                            seen_dims.add(d)
                if qgen_mode == "video":
                    # Force re-ask for ALL dims.
                    for q in audit.get("questions", []):
                        d = q.get("dim", "")
                        if d and d not in seen_dims:
                            bad_dims.append(d)
                            seen_dims.add(d)
                else:  # "both" — only re-ask low-confidence / dropped dims
                    for q in audit.get("questions", []):
                        d = q.get("dim", "")
                        if not d or d in seen_dims:
                            continue
                        agr = float(q.get("agreement", 0.0))
                        kept = bool(q.get("kept", False))
                        if (not kept) or agr < pivot_thresh:
                            bad_dims.append(d)
                            seen_dims.add(d)
                bad_dims = bad_dims[:pivot_max_dims]
                unreliable_dims_per_ex.append(bad_dims)
                avoid_qs_per_ex.append([
                    q.get("q", "") for q in audit.get("questions", [])
                    if q.get("q")
                ])

            n_to_reask = sum(1 for d in unreliable_dims_per_ex if d)
            n_dim_total = sum(len(d) for d in unreliable_dims_per_ex)
            logger.info(
                "[Step 3.6] pivot re-asking (mode=%s, thresh=%.2f): %d/%d videos "
                "trigger re-ask, %d dims total.",
                qgen_mode, pivot_thresh, n_to_reask, len(examples), n_dim_total,
            )

            if n_to_reask > 0 and hasattr(gen, "generate_questions_from_video"):
                # Sub-step A: video-grounded QGen.
                raw_qs = gen.generate_questions_from_video(
                    examples, unreliable_dims_per_ex,
                    avoid_questions_per_example=avoid_qs_per_ex,
                    max_tokens=dcfg.qgen_max_new_tokens,
                    max_pixels=teacher_qa_max_pixels,
                    fps=teacher_qa_fps,
                    audio_max_seconds=teacher_qa_audio_sec,
                )
                # Parse `[<dim>] q?` lines into per-video question lists.
                pivot_questions: list[list[str]] = []
                pivot_dims: list[list[str]] = []
                pivot_modalities: list[list[str]] = []
                from .qgen import modality_of_dim  # noqa: PLC0415
                import re as _re_pivot
                line_re = _re_pivot.compile(r"^\s*\[\s*([a-zA-Z_]+)\s*\]\s*(.+\?)\s*$")
                for raw, expected_dims in zip(raw_qs, unreliable_dims_per_ex):
                    if not raw or not expected_dims:
                        pivot_questions.append([])
                        pivot_dims.append([])
                        pivot_modalities.append([])
                        continue
                    parsed: list[tuple[str, str]] = []
                    for ln in (raw or "").splitlines():
                        m = line_re.match(ln.strip())
                        if m:
                            parsed.append((m.group(1).strip(), m.group(2).strip()))
                    # Align by expected dim order; pad with empties on under-fill.
                    pq: list[str] = []
                    pd: list[str] = []
                    used = [False] * len(parsed)
                    for d in expected_dims:
                        idx = next(
                            (i for i, (pdim, _q) in enumerate(parsed)
                             if not used[i] and pdim == d), None,
                        )
                        if idx is None and not all(used):
                            idx = next((i for i, u in enumerate(used) if not u), None)
                        if idx is not None:
                            used[idx] = True
                            pq.append(parsed[idx][1])
                            pd.append(d)
                    pivot_questions.append(pq)
                    pivot_dims.append(pd)
                    pivot_modalities.append([modality_of_dim(d) for d in pd])

                # Sub-step B: teacher QA with voting on pivot questions.
                # Skip videos with empty pivot question lists (they don't
                # need re-asking) by passing them through as no-ops.
                non_empty_idx = [
                    i for i, qs in enumerate(pivot_questions) if qs
                ]
                if non_empty_idx:
                    pivot_examples = [examples[i] for i in non_empty_idx]
                    pivot_qs_sub = [pivot_questions[i] for i in non_empty_idx]
                    pivot_dims_sub = [pivot_dims[i] for i in non_empty_idx]
                    pivot_mods_sub = [pivot_modalities[i] for i in non_empty_idx]

                    pivot_raw = gen.generate_teacher_qa(
                        pivot_examples, pivot_qs_sub,
                        max_tokens=dcfg.teacher_qa_max_tokens,
                        n_samples=teacher_n,
                        temperature=teacher_temp,
                        top_p=teacher_top_p,
                        max_pixels=teacher_qa_max_pixels,
                        fps=teacher_qa_fps,
                        audio_max_seconds=teacher_qa_audio_sec,
                    )
                    pivot_blocks, pivot_audit = vote_teacher_qa(
                        pivot_raw, pivot_qs_sub,
                        min_agreement=min_agreement,
                        drop_uncertain=True,
                        modalities_per_example=pivot_mods_sub,
                        dims_per_example=pivot_dims_sub,
                    )

                    # Sub-step C: merge new Q&A into qa_results.
                    n_added = 0
                    for sub_i, vid_i in enumerate(non_empty_idx):
                        new_block = pivot_blocks[sub_i] if sub_i < len(pivot_blocks) else ""
                        if not new_block:
                            continue
                        # Renumber the new questions so Q-numbers don't
                        # collide with the original ones.
                        existing = qa_results[vid_i] or ""
                        existing_count = sum(
                            1 for ln in existing.splitlines()
                            if ln.strip().startswith("Q")
                            and ":" in ln
                        )
                        renumbered = []
                        for ln in new_block.split("\n"):
                            if ln.startswith("Q") and ":" in ln:
                                # "Q1: ..." -> "Q{existing_count+i}: ..."
                                _, _, rest = ln.partition(":")
                                existing_count += 1
                                renumbered.append(f"Q{existing_count}:{rest}")
                            else:
                                renumbered.append(ln)
                        merged = (existing + "\n" if existing else "") + "\n".join(renumbered)
                        qa_results[vid_i] = merged.strip()
                        n_added += pivot_audit[sub_i].get("n_kept", 0)

                        # Append per-pivot-question entries to the audit.
                        qa_vote_audit[vid_i].setdefault("pivot_questions", [])
                        for pq_audit in pivot_audit[sub_i].get("questions", []):
                            pq_audit["src"] = "video"
                            qa_vote_audit[vid_i]["pivot_questions"].append(pq_audit)
                        qa_vote_audit[vid_i]["n_kept_pivot"] = pivot_audit[sub_i].get("n_kept", 0)
                        qa_vote_audit[vid_i]["n_questions_pivot"] = pivot_audit[sub_i].get("n_questions", 0)

                    logger.info(
                        "[Step 3.6] pivot re-ask done in %.1fs: added %d new "
                        "high-confidence Q&A across %d videos.",
                        time.time() - t0, n_added, len(non_empty_idx),
                    )

        t0 = time.time()
        # ----- Step 4: teacher revision (asymmetric video budget) -----
        rev_max_pixels = (
            getattr(dcfg, "teacher_revision_max_pixels", None)
            or teacher_qa_max_pixels
        )
        rev_fps = (
            getattr(dcfg, "teacher_revision_fps", None) or teacher_qa_fps
        )
        rev_audio_sec = (
            getattr(dcfg, "teacher_revision_audio_max_seconds", None)
            or teacher_qa_audio_sec
        )
        logger.info(
            "[Step 4/4] teacher revisions (max_pixels=%s, fps=%s) ...",
            rev_max_pixels, rev_fps,
        )
        teacher_caps_raw = gen.generate_teacher_revisions(
            examples, student_caps, qa_results,
            max_tokens=dcfg.teacher_max_tokens,
            max_pixels=rev_max_pixels,
            fps=rev_fps,
            audio_max_seconds=rev_audio_sec,
        )
        n_bad = sum(1 for c in teacher_caps_raw if c is None)
        logger.info(
            "[Step 4/4] done in %.1fs (kept=%d, skipped=%d)",
            time.time() - t0, len(examples) - n_bad, n_bad,
        )
        # Keep `questions` + `ref_answers` + voting audit + modalities
        # aligned to the final filter so the audit log gets the full chain.
        _, (teacher_caps, examples, student_caps, qa_results,
            questions, ref_answers, qa_vote_audit, modalities) = _filter_by(
            teacher_caps_raw, examples, student_caps, qa_results,
            questions, ref_answers, qa_vote_audit, modalities,
        )
    finally:
        gen.shutdown()

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    # Sidecar audit file: full teacher reasoning chain for every sample,
    # including ones that get filtered out. Useful for diagnosing
    # why visual perf drops while audio perf rises, low revision rate, etc.
    audit_path = output_path + ".audit.jsonl"
    n_written = 0
    n_skipped = 0
    n_quality_fail = 0
    n_no_revision = 0
    with open(output_path, "w", encoding="utf-8") as f, \
         open(audit_path, "w", encoding="utf-8") as af:
        for ex, sc, tc, qa, qs, refans, vote in zip(
            examples, student_caps, teacher_caps, qa_results,
            questions, ref_answers, qa_vote_audit,
        ):
            video = ex.video
            sc_s = (sc or "").strip()
            tc_s = (tc or "").strip()

            # Determine kept / drop reason BEFORE writing, so audit reflects
            # exactly what the training set contains.
            drop_reason: str | None = None
            if not isinstance(video, str) or not os.path.isfile(video):
                drop_reason = "video_missing"
            elif not sc_s or not tc_s:
                drop_reason = "empty_caption"
            elif not _output_quality_ok(sc_s):
                drop_reason = "student_quality_fail"
            elif not _output_quality_ok(tc_s):
                drop_reason = "teacher_quality_fail"

            metrics = _revision_metrics(sc_s, tc_s) if sc_s and tc_s else {
                "revised": False, "identical": False,
                "char_diff_ratio": None, "len_delta": None,
                "common_prefix": None, "common_suffix": None,
            }

            kept = drop_reason is None
            videoid = os.path.splitext(os.path.basename(video))[0] \
                if isinstance(video, str) else None

            # Per-sample audit record: complete teacher reasoning chain.
            audit_row = {
                "videoid": videoid,
                "video": video if isinstance(video, str) else None,
                "kept": kept,
                "drop_reason": drop_reason,
                "student_caption": sc_s,
                "questions": qs,                  # list[str]
                "qa_truth_raw": refans,           # str | list[str] (N samples)
                "qa_truth_formatted": qa,         # verified "Q: A" block fed to teacher
                "qa_vote": vote,                  # per-question voting audit
                "teacher_caption": tc_s,
                "metrics": metrics,
            }
            af.write(json.dumps(audit_row, ensure_ascii=False) + "\n")

            if not kept:
                if drop_reason in ("video_missing", "empty_caption"):
                    n_skipped += 1
                elif drop_reason in ("student_quality_fail", "teacher_quality_fail"):
                    n_quality_fail += 1
                continue

            if not metrics.get("revised", False):
                n_no_revision += 1

            row = {
                "messages": [
                    {"role": "user",
                     "content": _build_caption_prompt(video)},
                    {"role": "assistant", "content": tc_s},
                ],
                "teacher_prompt": _build_revision_prompt(sc_s, qa),
                "videos": [video],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_written += 1

    if n_quality_fail:
        logger.warning(
            "[PrepareSwift] Dropped %d samples due to degenerate output "
            "(repetition / garbage). If this number is high, the LoRA from "
            "the previous round may be corrupted.",
            n_quality_fail,
        )
    if n_written > 0:
        no_rev_pct = 100.0 * n_no_revision / n_written
        logger.info(
            "[PrepareSwift] Revision stats: %d/%d (%.1f%%) samples had "
            "teacher == student (no revision).",
            n_no_revision, n_written, no_rev_pct,
        )
    logger.info(
        "[PrepareSwift] Wrote %d rows (%d skipped, %d quality-filtered) to %s",
        n_written, n_skipped, n_quality_fail, output_path,
    )
    logger.info("[PrepareSwift] Audit log written to %s", audit_path)


def main():
    p = argparse.ArgumentParser(description="Build ms-swift OPSD data with dual-stream auditing and independent QA votes.")

    # Required
    p.add_argument("--model", required=True, help="Backbone model path")
    p.add_argument("--jsonl", required=True, help="Input JSONL dataset")
    p.add_argument("--output", required=True, help="Output JSONL path")

    # Data fields
    p.add_argument("--video-field", default="video")
    p.add_argument("--question-field", default="question")
    p.add_argument("--answer-field", default="answer")
    p.add_argument(
        "--video-cache-dir",
        default=None,
        help="Directory for downloaded videos. If not set, defaults to "
             "<jsonl_dir>/videos/ (sibling of the input jsonl).",
    )

    # Video / audio processing
    p.add_argument("--fps", type=float, default=1.0)
    p.add_argument("--max-pixels", type=int, default=151200)
    p.add_argument("--max-frames", type=int, default=100)
    p.add_argument("--use-audio", type=int, default=1, help="0 or 1")
    p.add_argument("--audio-sample-rate", type=int, default=16000)
    p.add_argument(
        "--audio-max-seconds", type=float, default=DEFAULT_AUDIO_MAX_SECONDS,
        help="Student uses the first 240 seconds by default. 0 uses the full track.",
    )
    p.add_argument("--audio-silence-sec", type=float, default=1.0)

    # Caption generation
    p.add_argument("--max-caption-tokens", type=int, default=DEFAULT_PHASE_A_MAX_NEW_TOKENS)
    p.add_argument("--caption-do-sample", type=int, default=1, help="0 or 1")
    p.add_argument("--caption-temperature", type=float, default=0.7)
    p.add_argument("--caption-min-tokens", type=int, default=80)
    p.add_argument("--teacher-max-tokens", type=int, default=DEFAULT_PHASE_A_MAX_NEW_TOKENS)
    p.add_argument("--teacher-qa-max-tokens", type=int, default=DEFAULT_PHASE_A_MAX_NEW_TOKENS)

    # Question generation
    p.add_argument("--questions-per-video", type=int, default=28)
    p.add_argument("--use-model-qgen", type=int, default=1, help="0 or 1")
    p.add_argument("--qgen-max-new-tokens", type=int, default=DEFAULT_PHASE_A_MAX_NEW_TOKENS)

    # ------------------------------------------------------------------
    # Self-consistency (Phase A teacher_qa) + asymmetric teacher inference.
    # ------------------------------------------------------------------
    p.add_argument(
        "--teacher-qa-n-samples", type=int, default=5,
        help="Self-consistency: sample N times for teacher_qa (CoT). N=1 = "
             "greedy. N=5 is recommended for self-consistency voting.",
    )
    p.add_argument(
        "--independent-qa-votes", action=argparse.BooleanOptionalAction, default=True,
        help="Give each example a distinct seed on every multi-sample QA pass "
             "(default). Disable to use the backend RNG for each request.",
    )
    p.add_argument(
        "--teacher-qa-temperature", type=float, default=0.7,
        help="Sampling temperature for teacher_qa when n_samples > 1.",
    )
    p.add_argument(
        "--teacher-qa-top-p", type=float, default=0.95,
        help="Nucleus top-p for teacher_qa when n_samples > 1.",
    )
    p.add_argument(
        "--teacher-qa-min-agreement", type=float, default=0.6,
        help="Drop a question if the top vote share is below this threshold "
             "(computed over successfully parsed answers). The revision "
             "prompt then sees only verified Q&A.",
    )
    p.add_argument(
        "--qgen-mode", default="both",
        choices=["caption", "both", "video"],
        help="Question-generation strategy. 'both' (default) = caption-"
             "grounded first, then video-grounded re-ask for low-confidence "
             "dims (Video QA stream). 'caption' = Q from student caption "
             "only. 'video' = force video-grounded re-ask for ALL dims in "
             "addition to caption-grounded.",
    )
    p.add_argument(
        "--qgen-pivot-agreement", type=float, default=0.6,
        help="Pivot threshold: a dim is considered 'low confidence' and "
             "triggers video-grounded re-ask if its caption-grounded vote "
             "agreement < this value (or the question was dropped).",
    )
    p.add_argument(
        "--qgen-pivot-max-dims", type=int, default=8,
        help="Cap on how many low-confidence dims per video to re-ask. "
             "Larger = more recall, more compute.",
    )
    p.add_argument(
        "--teacher-max-pixels", type=int, default=302400,
        help="Asymmetric video budget for teacher_qa (and revision unless "
             "overridden). 0 = inherit from --max-pixels (no asymmetry). "
             "Recommended: 2-3x the student value (e.g. 460800).",
    )
    p.add_argument(
        "--teacher-fps", type=float, default=1.0,
        help="Asymmetric fps for teacher steps. 0 = inherit from --fps.",
    )
    p.add_argument(
        "--teacher-audio-max-seconds", type=float, default=0.0,
        help="Teacher audio window in seconds. The default (0) inherits --audio-max-seconds.",
    )
    p.add_argument(
        "--teacher-revision-max-pixels", type=int, default=0,
        help="Override --teacher-max-pixels for the revision step only.",
    )
    p.add_argument(
        "--teacher-revision-fps", type=float, default=0.0,
        help="Override --teacher-fps for the revision step only.",
    )
    p.add_argument(
        "--teacher-revision-audio-max-seconds", type=float, default=0.0,
        help="Override the teacher audio window for revisions. 0 inherits --teacher-audio-max-seconds.",
    )

    # Backend selection
    p.add_argument(
        "--backend", default="vllm_dp", choices=["vllm", "vllm_dp", "hf"],
        help=(
            "Inference backend: "
            "'vllm' (single-proc, TP=N — needs TP | num_attn_heads); "
            "'vllm_dp' (multi-proc, one LLM(TP=1) per GPU — recommended for "
            "Qwen2.5-Omni; default); "
            "'hf' (native transformers, multi-GPU data parallel)."
        ),
    )
    p.add_argument(
        "--num-gpus", type=int, default=8,
        help="Number of GPUs for vllm_dp or HF data parallelism (ignored for vllm).",
    )
    p.add_argument(
        "--prep-threads", type=int, default=4,
        help="ThreadPool size PER WORKER for video/audio pre-decoding "
             "(vllm_dp backend only). Total concurrent decodes across the "
             "machine = prep_threads × num_gpus. Default 4 (i.e. 32 on an "
             "8-GPU node) is conservative on system RAM and disk IO. "
             "Bump up for fast NVMe + lots of RAM; lower if you see system "
             "OOM or disk thrash.",
    )

    # vLLM
    p.add_argument("--vllm-max-model-len", type=int, default=32768)
    p.add_argument("--vllm-max-num-seqs", type=int, default=16)
    p.add_argument("--vllm-gpu-mem", type=float, default=0.8)

    # LoRA (on-policy refresh)
    p.add_argument("--lora-path", default=None)
    p.add_argument("--lora-rank", type=int, default=64)

    # Dataset truncation
    p.add_argument(
        "--limit", type=int, default=None,
        help="Take FIRST N rows from the dataset (deterministic, fast).",
    )
    p.add_argument(
        "--random-limit", type=int, default=None,
        help="Randomly sample N rows (uses --random-seed). "
             "Wins over --limit when both are set. "
             "Useful for small debug subsets.",
    )
    p.add_argument(
        "--random-seed", type=int, default=42,
        help="Seed for --random-limit sampling (default: 42).",
    )
    p.add_argument(
        "--download-workers",
        type=int,
        default=32,
        help="Parallel download threads for remote video URLs.",
    )

    # Logging
    p.add_argument("--log-level", default="INFO")

    args = p.parse_args()
    # Normalise int-as-bool flags
    args.use_audio = bool(args.use_audio)
    args.caption_do_sample = bool(args.caption_do_sample)
    args.use_model_qgen = bool(args.use_model_qgen)

    _configure_logging(args.log_level)

    cfg = _build_cfg_from_args(args)

    dataset = build_vqa_dataset(
        jsonl_path=cfg.data.jsonl_path,
        video_cache_dir=cfg.data.video_cache_dir,
        video_field=cfg.data.video_field,
        question_field=cfg.data.question_field,
        answer_field=cfg.data.answer_field,
        limit=args.limit,
        random_limit=args.random_limit,
        random_seed=args.random_seed,
        download_workers=args.download_workers,
    )

    run_pipeline(cfg, dataset, args.output, backend=args.backend, num_gpus=args.num_gpus)


if __name__ == "__main__":
    main()
