"""vLLM offline batch generation backend for Phase A.

Replaces HuggingFace ``model.generate()`` with vLLM's offline ``LLM.generate()``
for significantly faster caption/QA generation via continuous batching and
PagedAttention.

Usage:
    from .vllm_backend import VLLMGenerator

    gen = VLLMGenerator(cfg)
    captions = gen.generate_captions(examples, data_cfg)
    gen.shutdown()  # free GPU memory before Phase B training
"""

from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Compat patch: transformers >= 5.x removed `all_special_tokens_extended`
# from tokenizer classes, but vLLM's get_cached_tokenizer still reads it.
# Monkey-patch the vLLM helper so it falls back gracefully.
# ---------------------------------------------------------------------------
def _patch_vllm_tokenizer_compat():
    try:
        import vllm.transformers_utils.tokenizer as _vllm_tok_mod
    except ImportError:
        return

    _orig_get_cached = getattr(_vllm_tok_mod, "get_cached_tokenizer", None)
    if _orig_get_cached is None or getattr(_orig_get_cached, "_patched", False):
        return

    def _patched_get_cached_tokenizer(tokenizer):
        if not hasattr(tokenizer, "all_special_tokens_extended"):
            tokenizer.all_special_tokens_extended = tokenizer.all_special_tokens
        return _orig_get_cached(tokenizer)

    _patched_get_cached_tokenizer._patched = True
    _vllm_tok_mod.get_cached_tokenizer = _patched_get_cached_tokenizer

_patch_vllm_tokenizer_compat()


# ---------------------------------------------------------------------------
# Compat patch: in transformers ~4.57, `Qwen2VLImageProcessor[Fast]` defines
# `min_pixels` / `max_pixels` as READ-ONLY properties (only fget, no fset).
# But ``ImageProcessingBase.__init__`` calls
# ``setattr(self, "min_pixels", value)`` for every constructor kwarg, which
# raises ``AttributeError: property … has no setter``.
#
# Older code paths in vLLM's qwen2_vl model also read these as flat
# attributes, which would have raised AttributeError on transformers >= 5.x
# where the attrs were nested inside ``.size``.
#
# Fix: replace the property with a (getter + setter) version. The setter
# stashes the value in ``self.__dict__`` (which then shadows the property
# on subsequent reads), so __init__ succeeds and reads still work.
# Idempotent: re-running on already-patched classes is a no-op.
# ---------------------------------------------------------------------------
def _patch_qwen2vl_image_processor_compat():
    def _make_prop(attr_name: str, fallback_size_keys: tuple):
        def _getter(self):
            if attr_name in self.__dict__:
                return self.__dict__[attr_name]
            size = getattr(self, "size", {}) or {}
            for k in fallback_size_keys:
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

from .data import (
    REVISION_PROMPT,
    VideoQAExample,
    load_audio_from_video,
)
from .config import DEFAULT_AUDIO_MAX_SECONDS, DEFAULT_PHASE_A_MAX_NEW_TOKENS

logger = logging.getLogger(__name__)

_DEFAULT_SYSTEM = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba "
    "Group, capable of perceiving auditory and visual inputs, as well as "
    "generating text and speech."
)

from .data import CAPTION_INSTRUCTION as _CAPTION_PROMPT  # noqa: E402


def _load_video_frames(video_path: str) -> np.ndarray:
    """Load video frames via ``qwen_omni_utils.fetch_video``.

    Mirrors the exact decode path used by ms-swift's Qwen2.5-Omni template
    (``replace_tag`` in ``qwen.py``) so that Phase A and Phase B see
    identical frames.  The returned array is ``uint8 (N, H, W, C)``.
    """
    import torch

    try:
        from qwen_omni_utils import fetch_video
    except ImportError:
        raise RuntimeError(
            "qwen_omni_utils is required for Qwen2.5-Omni video loading. "
            "Install with: pip install qwen-omni-utils"
        )

    video = fetch_video({"video": video_path})
    if isinstance(video, torch.Tensor):
        video = video.to(torch.uint8)
        return video.numpy()
    return np.asarray(video, dtype=np.uint8)


class VLLMGenerator:
    """Wraps vLLM offline ``LLM`` for batch generation in Phase A.

    Single-process design: vLLM internally manages multi-GPU workers via
    ``tensor_parallel_size`` (and optionally ``data_parallel_size``). This
    mirrors the swift-native ``VllmEngine`` usage pattern; do NOT wrap this
    class in ``torchrun`` — vLLM v1 will spawn its own ``EngineCore``
    subprocesses and that conflicts with an external launcher's TCPStore.

    GPU layout is controlled by env vars:
      * ``VLLM_TP_SIZE`` — tensor parallel size (default 1)
      * ``VLLM_DP_SIZE`` — data parallel replicas (default 1)
    Total GPUs used = TP × DP.
    """

    def __init__(self, cfg):
        from vllm import LLM

        self.cfg = cfg
        dcfg = cfg.decoupled
        data_cfg = cfg.data
        self._use_audio = bool(getattr(data_cfg, "use_audio_in_video", False))

        from .data import TEACHER_QA_PROMPT as _DEFAULT_TEACHER_QA_PROMPT
        self._caption_prompt = _CAPTION_PROMPT
        self._teacher_qa_prompt = _DEFAULT_TEACHER_QA_PROMPT

        tp = int(os.environ.get(
            "VLLM_TP_SIZE",
            str(getattr(dcfg, "vllm_tensor_parallel_size", 1)),
        )) or 1
        dp = int(os.environ.get(
            "VLLM_DP_SIZE",
            str(getattr(dcfg, "vllm_data_parallel_size", 1)),
        )) or 1

        # vLLM's single-process LLM class refuses dp>1:
        #   "LLM(data_parallel_size=N) is not supported for single-process
        #    usage and may hang."
        # Multi-process DP requires the explicit examples/offline_inference/
        # data_parallel.py launcher pattern, which doesn't fit our single
        # python -m soda.prepare_swift_data invocation. Fold DP into TP
        # so total GPU usage is preserved.
        if dp > 1:
            logger.warning(
                "[vLLM] DP=%d not supported in single-process LLM; "
                "folding into TP (TP %d -> %d, DP -> 1).",
                dp, tp, tp * dp,
            )
            tp = tp * dp
            dp = 1

        model_path = cfg.backbone.model_name_or_path
        lora_path = getattr(dcfg, "vllm_lora_path", None)

        llm_kwargs: dict[str, Any] = {
            "model": model_path,
            "trust_remote_code": cfg.backbone.trust_remote_code,
            "dtype": "bfloat16" if cfg.backbone.dtype == "bfloat16" else "auto",
            "max_model_len": getattr(dcfg, "vllm_max_model_len", 8192),
            "max_num_seqs": getattr(dcfg, "vllm_max_num_seqs", 32),
            "gpu_memory_utilization": getattr(dcfg, "vllm_gpu_memory_utilization", 0.85),
            "seed": 0,
            "enforce_eager": True,
            "limit_mm_per_prompt": {"video": 1, "audio": 1},
        }

        if tp > 1:
            llm_kwargs["tensor_parallel_size"] = tp
        if dp > 1:
            llm_kwargs["data_parallel_size"] = dp

        if lora_path:
            llm_kwargs["enable_lora"] = True
            llm_kwargs["max_lora_rank"] = cfg.lora.r

        logger.info(
            "[vLLM] Initializing LLM model=%s, tp=%d, dp=%d (total GPUs=%d) ...",
            model_path, tp, dp, tp * dp,
        )
        self.llm = LLM(**llm_kwargs)
        self._lora_path = lora_path

        self._audio_sr = getattr(data_cfg, "audio_sample_rate", 16000)
        self._audio_max_sec = getattr(data_cfg, "audio_max_seconds", DEFAULT_AUDIO_MAX_SECONDS)
        self._audio_silence_sec = getattr(data_cfg, "audio_silence_fallback_sec", 1.0)
        # Decode failure counters (rate-limited logging to avoid spam).
        self._decode_fail_frames = 0
        self._decode_fail_audio = 0

    def shutdown(self):
        """Release vLLM resources to free GPU memory for training."""
        import gc

        import torch

        if hasattr(self, "llm"):
            del self.llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("[vLLM] Shutdown complete, GPU memory released.")

    # ------------------------------------------------------------------
    # Prompt building
    # ------------------------------------------------------------------

    def _build_video_prompt(self, user_text: str) -> str:
        """Build raw prompt string with video (+ optional audio) placeholders.

        vLLM offline ``llm.generate()`` needs a dedicated placeholder token for
        every multimodal item so that ``_apply_prompt_updates`` can locate the
        insertion point.  For Qwen2.5-Omni:
            - Video placeholder: ``<|vision_bos|><|VIDEO|><|vision_eos|>``
            - Audio placeholder: ``<|audio_bos|><|AUDIO|><|audio_eos|>``

        When ``use_audio_in_video=True`` is passed via ``mm_processor_kwargs``,
        the model-specific processor interleaves audio + video embeddings via
        TMRoPE chunking.  We still need *both* placeholder tokens in the prompt.
        """
        video_block = "<|vision_bos|><|VIDEO|><|vision_eos|>"
        if self._use_audio:
            mm_block = video_block + "<|audio_bos|><|AUDIO|><|audio_eos|>"
        else:
            mm_block = video_block
        prompt = (
            f"<|im_start|>system\n{_DEFAULT_SYSTEM}<|im_end|>\n"
            f"<|im_start|>user\n"
            f"{mm_block}"
            f"{user_text}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        return prompt

    def _build_text_prompt(self, user_text: str, system_prompt: str | None = None) -> str:
        """Build raw prompt string for text-only generation."""
        sys = system_prompt or _DEFAULT_SYSTEM
        prompt = (
            f"<|im_start|>system\n{sys}<|im_end|>\n"
            f"<|im_start|>user\n{user_text}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        return prompt

    def _prepare_video_input(
        self, video_path: str, *, audio_max_seconds: float | None = None,
    ) -> dict[str, Any] | None:
        """Prepare multimodal data dict for a single video example.

        Returns ``None`` when the video / audio cannot be decoded (corrupted
        file, unsupported codec, bad container, etc.) so that the caller can
        skip the whole example instead of crashing the pipeline.
        """
        try:
            frames = _load_video_frames(video_path)
        except Exception as e:
            self._decode_fail_frames += 1
            # Only log the first few, then every 100th to keep logs readable.
            if self._decode_fail_frames <= 5 or self._decode_fail_frames % 100 == 0:
                logger.warning(
                    "[vLLM] Skipping corrupted video (frame decode failed) %s: %s",
                    video_path, e,
                )
            return None

        mm_data: dict[str, Any] = {"video": frames}

        if self._use_audio:
            try:
                audio = load_audio_from_video(
                    video_path,
                    sample_rate=self._audio_sr,
                    max_seconds=self._audio_max_sec if audio_max_seconds is None else audio_max_seconds,
                    silence_fallback_sec=self._audio_silence_sec,
                    strict=True,
                )
            except Exception as e:
                # No audio track (or decode failure) -> skip the whole sample.
                # With use_audio_in_video=True + TMRoPE, a silence fallback
                # gets dropped at the processor level but the <|AUDIO|>
                # placeholder remains in the prompt, causing vLLM to abort
                # with "Expected 0 prompt placeholders ... found 1".
                self._decode_fail_audio += 1
                if self._decode_fail_audio <= 5 or self._decode_fail_audio % 100 == 0:
                    logger.warning(
                        "[vLLM] Skipping video without usable audio track %s: %s",
                        video_path, e,
                    )
                return None
            mm_data["audio"] = (audio, self._audio_sr)

        # Align with swift's vllm path (ms-swift issue #8445): qwen_omni_utils
        # has already resized frames, so disable processor-side resize to avoid
        # a double-resize that breaks Qwen2.5-Omni grid_thw alignment.
        mm_processor_kwargs: dict[str, Any] = {"do_resize": False}
        if self._use_audio:
            mm_processor_kwargs["use_audio_in_video"] = True
        result: dict[str, Any] = {
            "multi_modal_data": mm_data,
            "mm_processor_kwargs": mm_processor_kwargs,
        }
        return result

    def _log_decode_summary(self, *, prefix: str) -> None:
        if self._decode_fail_frames or self._decode_fail_audio:
            logger.info(
                "%s decode failures so far: frames=%d, audio=%d",
                prefix, self._decode_fail_frames, self._decode_fail_audio,
            )

    # ------------------------------------------------------------------
    # Generation methods
    # ------------------------------------------------------------------

    def _make_lora_request(self):
        if not self._lora_path:
            return None
        from vllm.lora.request import LoRARequest
        return LoRARequest("adapter", 1, self._lora_path)

    def generate_captions(
        self,
        examples: list[VideoQAExample],
        *,
        max_tokens: int = DEFAULT_PHASE_A_MAX_NEW_TOKENS,
        min_tokens: int = 80,
        do_sample: bool = False,
        temperature: float = 0.7,
    ) -> list[str | None]:
        """Batch-generate captions for all examples using vLLM.

        Returns a list of length ``len(examples)``. Entries are ``None`` for
        examples whose video could not be decoded — callers should treat those
        positions as "skipped" and exclude them from downstream steps.
        """
        from vllm import SamplingParams

        if not examples:
            return []

        sampling = SamplingParams(
            max_tokens=max_tokens,
            min_tokens=max(1, min_tokens),
            temperature=temperature if do_sample else 0.0,
        )

        from tqdm.auto import tqdm

        inputs: list[dict[str, Any]] = []
        valid_idx: list[int] = []
        for i, ex in enumerate(tqdm(examples, desc="prep video (captions)", ncols=100)):
            video_path = ex.video
            if not isinstance(video_path, str) or not os.path.isfile(video_path):
                logger.warning("[vLLM] Skipping non-file video: %s", video_path)
                continue
            mm_input = self._prepare_video_input(video_path)
            if mm_input is None:
                continue
            inputs.append({
                "prompt": self._build_video_prompt(self._caption_prompt),
                **mm_input,
            })
            valid_idx.append(i)

        results: list[str | None] = [None] * len(examples)
        if not inputs:
            return results

        outputs = self.llm.generate(
            inputs,
            sampling_params=sampling,
            lora_request=self._make_lora_request(),
        )
        self._log_decode_summary(prefix="[vLLM][captions]")
        for vi, out in zip(valid_idx, outputs):
            results[vi] = out.outputs[0].text.strip()
        return results

    def generate_teacher_qa(
        self,
        examples: list[VideoQAExample],
        questions_per_example: list[list[str]],
        *,
        max_tokens: int = DEFAULT_PHASE_A_MAX_NEW_TOKENS,
        n_samples: int = 1,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_pixels: int | None = None,
        fps: float | None = None,
        audio_max_seconds: float | None = None,
    ) -> list[str | None]:
        """Teacher answers questions using video+audio.

        ``None`` at a position means the video for that example failed to
        decode — caller should drop the example.
        """
        from vllm import SamplingParams

        if not examples:
            return []

        if n_samples > 1:
            logger.warning(
                "[vLLM] generate_teacher_qa: n_samples=%d requested but single-process "
                "vLLM backend does not support self-consistency voting; falling back to "
                "greedy single-pass (n_samples=1).", n_samples,
            )

        sampling = SamplingParams(max_tokens=max_tokens, temperature=0.0)

        from tqdm.auto import tqdm

        inputs: list[dict[str, Any]] = []
        valid_idx: list[int] = []
        for i, (ex, qs) in enumerate(tqdm(
            list(zip(examples, questions_per_example)),
            desc="prep video (teacher_qa)", ncols=100,
        )):
            video_path = ex.video
            if not isinstance(video_path, str) or not os.path.isfile(video_path):
                logger.warning("[vLLM] Skipping non-file video: %s", video_path)
                continue
            mm_input = self._prepare_video_input(video_path, audio_max_seconds=audio_max_seconds)
            if mm_input is None:
                continue
            q_block = "\n".join(f"Q{j+1}: {q}" for j, q in enumerate(qs))
            user_text = self._teacher_qa_prompt.format(questions=q_block)
            inputs.append({
                "prompt": self._build_video_prompt(user_text),
                **mm_input,
            })
            valid_idx.append(i)

        results: list[str | None] = [None] * len(examples)
        if not inputs:
            return results

        outputs = self.llm.generate(
            inputs,
            sampling_params=sampling,
            lora_request=self._make_lora_request(),
        )
        self._log_decode_summary(prefix="[vLLM][teacher_qa]")
        for vi, out in zip(valid_idx, outputs):
            results[vi] = out.outputs[0].text.strip()
        return results

    def generate_teacher_revisions(
        self,
        examples: list[VideoQAExample],
        student_captions: list[str],
        qa_results: list[str],
        *,
        max_tokens: int = DEFAULT_PHASE_A_MAX_NEW_TOKENS,
        max_pixels: int | None = None,
        fps: float | None = None,
        audio_max_seconds: float | None = None,
    ) -> list[str | None]:
        """Teacher generates revised captions using privileged info.

        ``None`` at a position means the video for that example failed to
        decode — caller should drop the example.
        """
        from vllm import SamplingParams

        if not examples:
            return []

        sampling = SamplingParams(max_tokens=max_tokens, temperature=0.0)

        from tqdm.auto import tqdm

        inputs: list[dict[str, Any]] = []
        valid_idx: list[int] = []
        for i, (ex, cap, qa_res) in enumerate(tqdm(
            list(zip(examples, student_captions, qa_results)),
            desc="prep video (revisions)", ncols=100,
        )):
            video_path = ex.video
            if not isinstance(video_path, str) or not os.path.isfile(video_path):
                logger.warning("[vLLM] Skipping non-file video: %s", video_path)
                continue
            mm_input = self._prepare_video_input(video_path, audio_max_seconds=audio_max_seconds)
            if mm_input is None:
                continue
            user_text = REVISION_PROMPT.format(
                student_caption=cap.strip(),
                qa_results=qa_res.strip(),
            )
            inputs.append({
                "prompt": self._build_video_prompt(user_text),
                **mm_input,
            })
            valid_idx.append(i)

        results: list[str | None] = [None] * len(examples)
        if not inputs:
            return results

        outputs = self.llm.generate(
            inputs,
            sampling_params=sampling,
            lora_request=self._make_lora_request(),
        )
        self._log_decode_summary(prefix="[vLLM][revisions]")
        for vi, out in zip(valid_idx, outputs):
            results[vi] = out.outputs[0].text.strip()
        return results

    def generate_questions(
        self,
        captions: list[str],
        *,
        num_questions: int = 10,
        max_tokens: int = DEFAULT_PHASE_A_MAX_NEW_TOKENS,
    ) -> list[str]:
        """Model-based question generation from captions (text-only)."""
        from vllm import SamplingParams

        from .qgen import _QGEN_SYSTEM, _target_dim_sequence

        if not captions:
            return []

        sampling = SamplingParams(max_tokens=max_tokens, temperature=0.0)

        target_dims = _target_dim_sequence(num_questions)
        dim_list_str = ", ".join(target_dims)
        system = _QGEN_SYSTEM.format(n=num_questions)

        user_prefix = (
            "Video description (you CANNOT see the video, only this text):\n"
            "\"\"\"\n{cap}\n\"\"\"\n\n"
            "Produce EXACTLY {n} questions, one per line, strictly following the "
            "system-prompt format. The dimension of line i MUST be: {dims}. "
            "Remember: no yes/no questions, no copying phrases from the description, "
            "no preamble, no numbering."
        )

        inputs = []
        for cap in captions:
            user_text = user_prefix.format(
                cap=cap.strip(), n=num_questions, dims=dim_list_str,
            )
            inputs.append({"prompt": self._build_text_prompt(user_text, system_prompt=system)})

        outputs = self.llm.generate(
            inputs,
            sampling_params=sampling,
            lora_request=self._make_lora_request(),
        )
        return [o.outputs[0].text.strip() for o in outputs]
