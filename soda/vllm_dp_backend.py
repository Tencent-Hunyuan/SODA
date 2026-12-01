"""Multi-process vLLM data-parallel backend for Phase A.

One vLLM ``LLM(tensor_parallel_size=1)`` instance per GPU, spawned as a
separate Python process. This is the "one model per card" pattern the user
wants — full DP, no TP — and works around two vLLM constraints:

  * Single-process ``LLM`` refuses ``data_parallel_size > 1`` (raises
    "not supported for single-process usage and may hang").
  * Qwen2.5-Omni 7B has 28 attention heads; valid TP sizes are 1/2/4/7/14/28,
    so ``TP=8`` is not allowed.

Design mirrors ``hf_backend.py``:
  * No torch / vllm imports at module top — they would initialise CUDA in
    the parent before the spawn child can set ``CUDA_VISIBLE_DEVICES``.
  * Stdlib ``multiprocessing`` (not ``torch.multiprocessing``).
  * Each worker reads its task chunk, runs vLLM, writes JSONL results.
  * Main process aggregates per-task progress via a shared ``mp.Value``.

vLLM advantage over the HF backend: the worker submits ALL its tasks to one
``llm.generate(...)`` call and lets vLLM continuous-batching schedule them.
Throughput is much higher than per-task ``model.generate()`` in transformers.
"""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
import tempfile
import time
from typing import TYPE_CHECKING, Any

# CRITICAL: do NOT import torch / vllm / .data at module top. See module
# docstring + hf_backend.py for why.

if TYPE_CHECKING:
    from .data import VideoQAExample

logger = logging.getLogger(__name__)

_DEFAULT_SYSTEM = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba "
    "Group, capable of perceiving auditory and visual inputs, as well as "
    "generating text and speech."
)

from .config import DEFAULT_AUDIO_MAX_SECONDS, DEFAULT_PHASE_A_MAX_NEW_TOKENS
from .prompts import ACADEMIC_CAPTION_INSTRUCTION as _CAPTION_PROMPT


# -----------------------------------------------------------------------
# Worker process: one GPU, one vLLM(TP=1) instance, one task chunk
# -----------------------------------------------------------------------

def _patch_vllm_compat_in_worker() -> None:
    """transformers-version compat patches required by vLLM's tokenizer
    helper and Qwen2VL image processor.

    NOTE on min_pixels/max_pixels: in transformers ~4.57 these are READ-ONLY
    properties, but ``ImageProcessingBase.__init__`` does
    ``setattr(self, "min_pixels", value)`` for every kwarg → AttributeError.
    The fix is to FORCE-REPLACE the property with a (getter + setter) version
    that stashes writes in ``self.__dict__``. Re-checking "is it already a
    property" and skipping is the OLD broken pattern that lets the original
    read-only property stick around.
    """
    try:
        import vllm.transformers_utils.tokenizer as _vllm_tok_mod
        _orig_get_cached = getattr(_vllm_tok_mod, "get_cached_tokenizer", None)
        if _orig_get_cached is not None and not getattr(_orig_get_cached, "_patched", False):
            def _patched(tokenizer):
                if not hasattr(tokenizer, "all_special_tokens_extended"):
                    tokenizer.all_special_tokens_extended = tokenizer.all_special_tokens
                return _orig_get_cached(tokenizer)
            _patched._patched = True
            _vllm_tok_mod.get_cached_tokenizer = _patched
    except ImportError:
        pass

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


def _build_video_prompt(
    user_text: str, *, use_audio: bool, system_prompt: str | None = None,
) -> str:
    video_block = "<|vision_bos|><|VIDEO|><|vision_eos|>"
    # With use_audio_in_video, vLLM expands the video placeholder into
    # interleaved video/audio tokens using the separately supplied waveform.
    mm_block = video_block
    return (
        f"<|im_start|>system\n{system_prompt or _DEFAULT_SYSTEM}<|im_end|>\n"
        f"<|im_start|>user\n{mm_block}{user_text}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def _build_text_prompt(user_text: str, system_prompt: str | None = None) -> str:
    sys = system_prompt or _DEFAULT_SYSTEM
    return (
        f"<|im_start|>system\n{sys}<|im_end|>\n"
        f"<|im_start|>user\n{user_text}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def _sampling_kwargs(task: dict) -> dict:
    """Translate a generation task to vLLM SamplingParams arguments."""
    sampling = bool(task.get("do_sample", False)) and float(task.get("temperature", 0)) > 0
    kwargs = {
        "max_tokens": int(task.get("max_new_tokens", DEFAULT_PHASE_A_MAX_NEW_TOKENS)),
        "min_tokens": max(1, int(task.get("min_new_tokens", 1))),
        "temperature": float(task["temperature"]) if sampling else 0.0,
        "n": max(1, int(task.get("n_samples", 1))),
        "top_p": float(task.get("top_p", 0.95)) if sampling else 1.0,
        "top_k": int(task.get("top_k", 20)) if sampling else -1,
    }
    if "sampling_seed" in task:
        kwargs["seed"] = int(task["sampling_seed"])
    return kwargs


def _with_media_defaults(task: dict, data_cfg) -> dict:
    """Resolve base media settings without overwriting teacher overrides."""
    result = dict(task)
    if result.get("video_path"):
        for name in ("max_pixels", "fps", "max_frames", "audio_max_seconds"):
            if result.get(name) is None:
                result[name] = getattr(data_cfg, name)
    return result


def _worker(
    gpu_id: int,
    ckpt: str,
    lora_path: str | None,
    use_audio: bool,
    audio_sr: int,
    audio_max_sec: float,
    audio_silence_sec: float,
    max_model_len: int,
    max_num_seqs: int,
    gpu_mem: float,
    lora_rank: int,
    prep_threads: int,
    tasks: list[dict],
    out_path: str,
    log_path: str,
    counter,
    prep_counter,
    error_counter,
    seed: int = 0,
    audio_fallback: bool = False,
):
    """One worker = one process = one GPU = one vLLM(TP=1) instance.

    All stdout/stderr (vLLM init logs, exceptions, etc.) is redirected to
    ``log_path`` so the parent console can show ONLY a single tqdm bar.
    Fatal failures are detected via process exit code; the user is pointed
    at the per-worker log on error.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    # Let vLLM allocate open ports dynamically for each engine. Fixed
    # per-GPU ports can collide with another socket during startup.
    os.environ.pop("VLLM_PORT", None)
    os.environ.setdefault("VLLM_LOGGING_LEVEL", "ERROR")
    os.environ.setdefault("VLLM_CONFIGURE_LOGGING", "0")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    # Redirect everything to the per-worker log file so the parent console
    # stays clean (just the tqdm bar). Use os.dup2 so even C-level prints
    # from vLLM / CUDA / NCCL get captured.
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    log_fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.dup2(log_fd, 1)  # stdout
    os.dup2(log_fd, 2)  # stderr
    os.close(log_fd)

    # Defensive: scrub any TP/DP env that an outer launcher might have set,
    # since this worker MUST run TP=1 / DP=1.
    for k in ("VLLM_TP_SIZE", "VLLM_DP_SIZE"):
        os.environ.pop(k, None)

    # Silence noisy loggers BEFORE importing vLLM / transformers.
    import warnings  # noqa: PLC0415
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    for name in ("vllm", "transformers", "qwen_omni_utils", "torchvision",
                 "av", "PIL", "urllib3", "filelock", "fsspec"):
        logging.getLogger(name).setLevel(logging.ERROR)

    # CRITICAL: import torch / vllm AFTER setting CUDA_VISIBLE_DEVICES.
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: F401, PLC0415

    _patch_vllm_compat_in_worker()

    from vllm import LLM, SamplingParams  # noqa: PLC0415
    from vllm.lora.request import LoRARequest  # noqa: PLC0415

    # Decide LoRA setup
    enable_lora = bool(lora_path)
    llm_kwargs: dict[str, Any] = {
        "model": ckpt,
        "trust_remote_code": True,
        "dtype": "bfloat16",
        "max_model_len": max_model_len,
        "max_num_seqs": max_num_seqs,
        "gpu_memory_utilization": gpu_mem,
        "seed": seed,
        "enforce_eager": True,
        "limit_mm_per_prompt": {"video": 1, "audio": 1},
        "tensor_parallel_size": 1,
        # Audio and video must be processed together even when one modality
        # matches a prior request (e.g. different teacher pixel budgets).
        "mm_processor_cache_gb": 0,
    }
    if enable_lora:
        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = lora_rank

    print(
        f"[GPU {gpu_id}] init vLLM (TP=1, model={os.path.basename(ckpt)}, "
        f"lora={'yes' if enable_lora else 'no'}, n_tasks={len(tasks)})",
        flush=True,
    )
    llm = LLM(**llm_kwargs)
    lora_req = LoRARequest("adapter", 1, lora_path) if enable_lora else None
    print(f"[GPU {gpu_id}] vLLM ready", flush=True)

    # ------------------------------------------------------------------
    # Build vLLM inputs (prompt + mm_data) for every task.
    # ------------------------------------------------------------------
    from qwen_omni_utils import fetch_video  # noqa: PLC0415
    from .data import load_audio_from_video  # noqa: PLC0415

    def _load_video_frames(
        video_path: str,
        max_pixels: int | None = None,
        fps: float | None = None,
        max_frames: int | None = None,
    ) -> tuple[np.ndarray, float]:
        spec: dict[str, Any] = {"video": video_path}
        # qwen_omni_utils.fetch_video reads max_pixels/fps from the spec dict
        # if provided; otherwise falls back to env vars (VIDEO_MAX_PIXELS / FPS).
        # Used for asymmetric teacher inference (higher resolution / fps for
        # the teacher revision step than the student caption step).
        if max_pixels is not None:
            spec["max_pixels"] = int(max_pixels)
        if fps is not None:
            spec["fps"] = float(fps)
        # max_frames caps the number of sampled frames (smart_nframes reads
        # spec["max_frames"]). CRITICAL for long videos: without it, the loader
        # samples up to the hard-coded FPS_MAX_FRAMES=768, blowing past the 3B
        # 32768 context. Global default via env FPS_MAX_FRAMES so eval inputs
        # don't need per-record edits.
        if max_frames is None:
            _env_mf = os.environ.get("FPS_MAX_FRAMES") or os.environ.get("VIDEO_MAX_FRAMES")
            if _env_mf:
                max_frames = int(_env_mf)
        if max_frames is not None:
            spec["max_frames"] = int(max_frames)
        v, sampled_fps = fetch_video(spec, return_video_sample_fps=True)
        if isinstance(v, torch.Tensor):
            v = v.to(torch.uint8).numpy()
        return np.asarray(v, dtype=np.uint8), float(sampled_fps)

    # ------------------------------------------------------------------
    # Preprocess all tasks in parallel (ThreadPool, since PyAV / numpy
    # release the GIL during video & audio decode). Without this each
    # worker would sit on 0% GPU util for minutes while it sequentially
    # decodes 250 videos before submitting anything to vLLM.
    # ------------------------------------------------------------------
    from concurrent.futures import ThreadPoolExecutor, as_completed  # noqa: PLC0415

    def _prep_one(task: dict) -> tuple[int, dict | None, Any | None, str | None]:
        """Returns (task_idx, vllm_input | None, sampling_params | None, error_msg | None)."""
        t_idx = int(task["idx"])
        video_path = task.get("video_path")
        user_text = task["user_text"]
        sys_prompt = task.get("system_prompt") or _DEFAULT_SYSTEM
        # Per-task asymmetric video/audio decoding (used for teacher steps).
        task_max_pixels = task.get("max_pixels")
        task_fps = task.get("fps")
        task_max_frames = task.get("max_frames")
        task_audio_max_sec = task.get("audio_max_seconds")

        sp = SamplingParams(**_sampling_kwargs(task))

        if not video_path:
            prompt = _build_text_prompt(user_text, system_prompt=sys_prompt)
            return t_idx, {"prompt": prompt}, sp, None

        try:
            frames, sampled_fps = _load_video_frames(
                video_path,
                max_pixels=task_max_pixels,
                fps=task_fps,
                max_frames=task_max_frames,
            )
        except Exception as e:
            return t_idx, None, None, f"frame_decode: {type(e).__name__}: {e}"

        mm_data: dict[str, Any] = {"video": frames}
        mm_processor_kwargs: dict[str, Any] = {"do_resize": False, "fps": sampled_fps}

        actually_has_audio = False
        if use_audio:
            try:
                audio = load_audio_from_video(
                    video_path,
                    sample_rate=audio_sr,
                    max_seconds=float(task_audio_max_sec) if task_audio_max_sec is not None else audio_max_sec,
                    silence_fallback_sec=audio_silence_sec,
                    strict=True,
                )
                mm_data["audio"] = (audio, audio_sr)
                mm_processor_kwargs["use_audio_in_video"] = True
                actually_has_audio = True
            except Exception as e:
                if audio_fallback:
                    actually_has_audio = False
                else:
                    return t_idx, None, None, f"audio_decode: {type(e).__name__}: {e}"

        prompt = _build_video_prompt(
            user_text, use_audio=actually_has_audio, system_prompt=sys_prompt,
        )
        vllm_input = {
            "prompt": prompt,
            "multi_modal_data": mm_data,
            "mm_processor_kwargs": mm_processor_kwargs,
        }
        return t_idx, vllm_input, sp, None

    # Per-task results keyed by task idx for stable ordering.
    prep_inputs: dict[int, dict] = {}
    prep_sp: dict[int, Any] = {}
    failed_pre: list[tuple[int, str]] = []

    # Cap by len(tasks); never less than 1.
    n_prep_workers = max(1, min(int(prep_threads), len(tasks)))
    print(
        f"[GPU {gpu_id}] prep {len(tasks)} tasks ({n_prep_workers} threads, "
        f"system-wide concurrent decodes ≈ {n_prep_workers} × N_workers)",
        flush=True,
    )
    t_prep0 = time.time()

    with ThreadPoolExecutor(max_workers=n_prep_workers) as pool:
        futures = [pool.submit(_prep_one, t) for t in tasks]
        for fut in as_completed(futures):
            t_idx, vllm_input, sp, err = fut.result()
            if err is not None:
                failed_pre.append((t_idx, err))
            else:
                prep_inputs[t_idx] = vllm_input
                prep_sp[t_idx] = sp
            with prep_counter.get_lock():
                prep_counter.value += 1

    print(f"[GPU {gpu_id}] prep done in {time.time() - t_prep0:.1f}s", flush=True)

    # Re-emit in original task-list order so out_idx_map and inputs stay
    # aligned (matters because we round-robin chunk in the main process).
    inputs: list[dict[str, Any]] = []
    sampling_params: list[Any] = []
    out_idx_map: list[int] = []
    for task in tasks:
        t_idx = int(task["idx"])
        if t_idx in prep_inputs:
            inputs.append(prep_inputs[t_idx])
            sampling_params.append(prep_sp[t_idx])
            out_idx_map.append(t_idx)

    # Write any pre-decode failures immediately (so partial results survive).
    # Include the actual error message so the parent can summarise.
    out_f = open(out_path, "w", encoding="utf-8")
    for t_idx, err in failed_pre:
        out_f.write(json.dumps(
            {"idx": t_idx, "output": None, "error": err},
            ensure_ascii=False,
        ) + "\n")
        with error_counter.get_lock():
            error_counter.value += 1
        with counter.get_lock():
            counter.value += 1
    out_f.flush()
    if failed_pre:
        print(f"[GPU {gpu_id}] {len(failed_pre)} tasks failed at decode",
              flush=True)

    if not inputs:
        out_f.close()
        return

    # ------------------------------------------------------------------
    # Submit inputs to vLLM. First try the fast path (all at once). If
    # that fails (e.g. one prompt exceeds max_model_len), fall back to
    # per-input submission so only the offending sample is skipped.
    # ------------------------------------------------------------------
    print(f"[GPU {gpu_id}] llm.generate on {len(inputs)} inputs", flush=True)
    t0 = time.time()
    outputs = None
    try:
        outputs = llm.generate(
            inputs,
            sampling_params=sampling_params,
            lora_request=lora_req,
            use_tqdm=False,
        )
    except Exception as e:
        import traceback as _tb
        print(f"[GPU {gpu_id}] Batch generate failed ({type(e).__name__}), "
              f"falling back to per-input mode: {str(e)[:500]}", flush=True)

    if outputs is None:
        # Per-input fallback: submit one at a time, skip failures.
        outputs_map: dict[int, Any] = {}
        skipped = 0
        for i, (inp, sp, t_idx) in enumerate(
            zip(inputs, sampling_params, out_idx_map)
        ):
            try:
                result = llm.generate(
                    [inp],
                    sampling_params=[sp],
                    lora_request=lora_req,
                    use_tqdm=False,
                )
                outputs_map[t_idx] = result[0]
            except Exception as e_inner:
                err_msg = f"prompt_too_long_or_generate_error: {type(e_inner).__name__}: {e_inner}"
                print(f"[GPU {gpu_id}] Skipping task {t_idx}: {err_msg}",
                      flush=True)
                out_f.write(json.dumps(
                    {"idx": t_idx, "output": None, "error": err_msg},
                    ensure_ascii=False,
                ) + "\n")
                skipped += 1
                with error_counter.get_lock():
                    error_counter.value += 1
                with counter.get_lock():
                    counter.value += 1

        elapsed = time.time() - t0
        print(f"[GPU {gpu_id}] per-input generate done in {elapsed:.1f}s "
              f"(skipped {skipped}/{len(inputs)})", flush=True)

        for t_idx in out_idx_map:
            if t_idx in outputs_map:
                out = outputs_map[t_idx]
                err = None
                texts: list[str] = []
                try:
                    for c in (out.outputs or []):
                        t = c.text.strip() if c.text else ""
                        texts.append(t)
                except Exception as e2:
                    texts = []
                    err = f"decode_output: {type(e2).__name__}: {e2}"
                non_empty = [t for t in texts if t]
                if not non_empty:
                    if err is None:
                        err = "empty_output"
                    with error_counter.get_lock():
                        error_counter.value += 1
                    rec: dict[str, Any] = {"idx": t_idx, "outputs": [], "output": None}
                else:
                    rec = {"idx": t_idx, "outputs": texts, "output": non_empty[0]}
                if err is not None:
                    rec["error"] = err
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                with counter.get_lock():
                    counter.value += 1

        out_f.flush()
        out_f.close()
        return

    elapsed = time.time() - t0
    print(f"[GPU {gpu_id}] llm.generate done in {elapsed:.1f}s "
          f"({len(inputs)/elapsed:.2f} req/s)", flush=True)

    # ------------------------------------------------------------------
    # Write per-task results.
    # When SamplingParams.n > 1, out.outputs has N completions. We always
    # emit a list and let the parent decide whether to flatten or vote.
    # ------------------------------------------------------------------
    for t_idx, out in zip(out_idx_map, outputs):
        err = None
        texts: list[str] = []
        try:
            for c in (out.outputs or []):
                t = c.text.strip() if c.text else ""
                texts.append(t)
        except Exception as e:
            texts = []
            err = f"decode_output: {type(e).__name__}: {e}"
        non_empty = [t for t in texts if t]
        if not non_empty:
            if err is None:
                err = "empty_output"
            with error_counter.get_lock():
                error_counter.value += 1
            rec: dict[str, Any] = {"idx": t_idx, "outputs": [], "output": None}
        else:
            rec = {"idx": t_idx, "outputs": texts, "output": non_empty[0]}
        if err is not None:
            rec["error"] = err
        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        with counter.get_lock():
            counter.value += 1

    out_f.flush()
    out_f.close()


# -----------------------------------------------------------------------
# Public API: same shape as VLLMGenerator / HFGenerator
# -----------------------------------------------------------------------

class VLLMDPGenerator:
    """Multi-process vLLM data-parallel: one ``LLM(TP=1)`` per GPU.

    Drop-in replacement for ``VLLMGenerator`` / ``HFGenerator``: same four
    ``generate_*`` methods.
    """

    def __init__(self, cfg, num_gpus: int = 8, prep_threads: int = 4):
        """
        Args:
            cfg: SODAConfig.
            num_gpus: how many physical GPUs to spawn workers on.
            prep_threads: ThreadPool size PER WORKER for video/audio
                pre-decoding. Total system-wide concurrent decodes is
                ``prep_threads × num_gpus``. Defaults to 4 (so 4×8 = 32
                decodes for an 8-GPU node), which is conservative on
                system RAM and disk IO. Bump up for fast NVMe + lots of
                RAM; lower if you see system OOM or disk thrash.
        """
        self.cfg = cfg
        dcfg = cfg.decoupled
        data_cfg = cfg.data

        self._model_path = cfg.backbone.model_name_or_path
        self._lora_path = getattr(dcfg, "vllm_lora_path", None)
        self._lora_rank = int(getattr(cfg.lora, "r", 16))
        self._max_model_len = int(getattr(dcfg, "vllm_max_model_len", 8192))
        self._max_num_seqs = int(getattr(dcfg, "vllm_max_num_seqs", 32))
        self._gpu_mem = float(getattr(dcfg, "vllm_gpu_memory_utilization", 0.85))
        self._prep_threads = max(1, int(prep_threads))

        self._use_audio = bool(getattr(data_cfg, "use_audio_in_video", False))
        self._audio_sr = int(getattr(data_cfg, "audio_sample_rate", 16000))
        self._audio_max_sec = float(getattr(data_cfg, "audio_max_seconds", DEFAULT_AUDIO_MAX_SECONDS))
        self._audio_silence_sec = float(getattr(data_cfg, "audio_silence_fallback_sec", 1.0))

        from .data import TEACHER_QA_PROMPT  # noqa: PLC0415
        self._caption_prompt = _CAPTION_PROMPT
        self._teacher_qa_prompt = TEACHER_QA_PROMPT

        # Resolve visible GPUs (respect outer CUDA_VISIBLE_DEVICES).
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if visible:
            avail = [int(g) for g in visible.split(",") if g.strip()]
        else:
            avail = list(range(num_gpus))
        self._gpu_ids = avail[:num_gpus]
        self._num_gpus = len(self._gpu_ids)
        if self._num_gpus == 0:
            raise RuntimeError("VLLMDPGenerator: no visible GPUs available.")

    def shutdown(self):
        """Workers exit and free their GPU memory automatically when their
        Process terminates. Nothing for the parent to clean up."""

    # ------------------------------------------------------------------
    # Internal: dispatch a list of tasks across the GPUs.
    # ------------------------------------------------------------------
    def _run_parallel(
        self,
        tasks: list[dict],
        desc: str,
        return_all_samples: bool = False,
    ) -> list[Any]:
        """Dispatch tasks across workers.

        Returns:
          - If ``return_all_samples`` is False (default), a list of the first
            non-empty completion per task (``list[str | None]``).
          - If True, a list of N-completion lists per task
            (``list[list[str] | None]``), suitable for majority voting when
            SamplingParams.n > 1 was set per task.
        """
        if not tasks:
            return []

        n_workers = min(self._num_gpus, len(tasks))
        gpu_ids = self._gpu_ids[:n_workers]

        # Round-robin chunking — balances load across workers because per-
        # video runtimes vary (longer videos take more vision tokens).
        chunks: list[list[dict]] = [[] for _ in range(n_workers)]
        for i, t in enumerate(tasks):
            chunks[i % n_workers].append(_with_media_defaults(t, self.cfg.data))

        ctx = mp.get_context("spawn")
        counter = ctx.Value("i", 0)
        prep_counter = ctx.Value("i", 0)
        error_counter = ctx.Value("i", 0)

        tmp_dir = tempfile.mkdtemp(prefix="vllm_dp_")
        tmp_paths = [os.path.join(tmp_dir, f"chunk_{i}.jsonl") for i in range(n_workers)]
        log_paths = [os.path.join(tmp_dir, f"worker_gpu{gpu_ids[i]}.log")
                     for i in range(n_workers)]
        procs: list = []
        proc_gpu: list[int] = []
        for i, (gpu_id, chunk) in enumerate(zip(gpu_ids, chunks)):
            if not chunk:
                continue
            p = ctx.Process(
                target=_worker,
                args=(
                    gpu_id, self._model_path, self._lora_path,
                    self._use_audio, self._audio_sr,
                    self._audio_max_sec, self._audio_silence_sec,
                    self._max_model_len, self._max_num_seqs, self._gpu_mem,
                    self._lora_rank, self._prep_threads,
                    chunk, tmp_paths[i], log_paths[i],
                    counter, prep_counter, error_counter,
                ),
            )
            p.start()
            procs.append(p)
            proc_gpu.append(gpu_id)

        from tqdm.auto import tqdm  # noqa: PLC0415
        total = len(tasks)
        pbar = tqdm(total=total, desc=f"{desc} ({n_workers} GPUs)",
                    ncols=110, dynamic_ncols=False)
        last_gen = 0
        last_prep = 0
        while any(p.is_alive() for p in procs):
            time.sleep(1.0)
            cur_gen = counter.value
            cur_prep = prep_counter.value
            if cur_gen > last_gen:
                pbar.update(cur_gen - last_gen)
                last_gen = cur_gen
            if cur_prep != last_prep or cur_gen != last_gen:
                pbar.set_postfix_str(
                    f"prep={cur_prep}/{total} err={error_counter.value}",
                    refresh=False,
                )
                last_prep = cur_prep
                pbar.refresh()
        # Final flush after workers exit.
        cur_gen = counter.value
        if cur_gen > last_gen:
            pbar.update(cur_gen - last_gen)
        pbar.set_postfix_str(
            f"prep={prep_counter.value}/{total} err={error_counter.value}",
            refresh=True,
        )
        pbar.close()

        for p in procs:
            p.join()

        # Surface any worker that died abnormally (vLLM init crash, OOM,
        # etc.). Stdout/stderr was redirected to per-worker log files;
        # point the user at them instead of dumping to console.
        bad = [(g, lp, p.exitcode) for g, lp, p in zip(proc_gpu, log_paths, procs)
               if p.exitcode not in (0, None)]
        if bad:
            for g, lp, ec in bad:
                logger.error(
                    "[vLLM-DP] worker on GPU %d exited with code %s — see %s",
                    g, ec, lp,
                )

        # Aggregate results from all chunk files (sorted by global idx).
        # Also collect per-task error messages so we can summarise the most
        # common failure modes on the console.
        all_results: dict[int, Any] = {}
        err_counts: dict[str, int] = {}
        err_examples: dict[str, str] = {}  # head of message per category
        for tp in tmp_paths:
            if not os.path.exists(tp):
                continue
            with open(tp, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    item = json.loads(line)
                    if return_all_samples:
                        outs = item.get("outputs") or []
                        all_results[item["idx"]] = outs if outs else None
                    else:
                        all_results[item["idx"]] = item.get("output")
                    err = item.get("error")
                    if err:
                        # Bucket by "category: ExceptionType" (drop the
                        # specific message body, which varies per task).
                        head = err.split(":", 2)
                        cat = ":".join(head[:2]).strip() if len(head) >= 2 else err
                        err_counts[cat] = err_counts.get(cat, 0) + 1
                        if cat not in err_examples:
                            err_examples[cat] = err[:200]
            if not bad and error_counter.value == 0:
                try:
                    os.remove(tp)
                except OSError:
                    pass

        n_err = error_counter.value
        # Keep worker log files when any worker failed OR when any task
        # errored — debugging is impossible without them.
        keep_logs = bool(bad) or n_err > 0
        if not keep_logs:
            for lp in log_paths:
                try:
                    os.remove(lp)
                except OSError:
                    pass
            try:
                os.rmdir(tmp_dir)
            except OSError:
                pass

        if n_err:
            logger.warning("[vLLM-DP] %d/%d tasks failed during %s",
                           n_err, total, desc)
            # Top 5 error categories.
            top = sorted(err_counts.items(), key=lambda kv: -kv[1])[:5]
            for cat, cnt in top:
                example = err_examples.get(cat, "")
                logger.warning("  %5d × %s    e.g. %s", cnt, cat, example)
            logger.warning("  full per-worker logs kept at: %s", tmp_dir)

        if bad or n_err:
            raise RuntimeError(f"vLLM {desc} failed: workers={len(bad)}, tasks={n_err}; logs: {tmp_dir}")
        return [all_results.get(i) for i in range(len(tasks))]

    # ------------------------------------------------------------------
    # Generation methods (same signatures as VLLMGenerator)
    # ------------------------------------------------------------------
    def generate_captions(
        self,
        examples: list[VideoQAExample],
        *,
        max_tokens: int = DEFAULT_PHASE_A_MAX_NEW_TOKENS,
        min_tokens: int = 80,
        do_sample: bool = False,
        temperature: float = 0.7,
    ) -> list[str | None]:
        if not examples:
            return []

        tasks: list[dict] = []
        valid_idx: list[int] = []
        for i, ex in enumerate(examples):
            video_path = ex.video
            if not isinstance(video_path, str) or not os.path.isfile(video_path):
                continue
            tasks.append({
                "idx": len(tasks),
                "video_path": video_path,
                "user_text": self._caption_prompt,
                "max_new_tokens": max_tokens,
                "min_new_tokens": max(1, min_tokens),
                "do_sample": do_sample,
                "temperature": temperature if do_sample else 0.0,
            })
            valid_idx.append(i)

        logger.info("[vLLM-DP] generate_captions on %d examples / %d GPUs ...",
                    len(tasks), min(self._num_gpus, len(tasks)))
        t0 = time.time()
        raw = self._run_parallel(tasks, desc="captions")
        logger.info("[vLLM-DP] captions done in %.1fs", time.time() - t0)

        results: list[str | None] = [None] * len(examples)
        for k, vi in enumerate(valid_idx):
            results[vi] = raw[k] if k < len(raw) else None
        return results

    def generate_teacher_qa(
        self,
        examples: list[VideoQAExample],
        questions_per_example: list[list[str]],
        *,
        max_tokens: int = DEFAULT_PHASE_A_MAX_NEW_TOKENS,
        n_samples: int = 5,
        temperature: float = 0.7,
        top_p: float = 0.95,
        max_pixels: int | None = None,
        fps: float | None = None,
        audio_max_seconds: float | None = None,
    ) -> list[Any]:
        """Run teacher Q&A.

        Args:
            n_samples: number of passes. When >1, returns N
                completions per example for downstream majority voting.
            temperature / top_p: only used when n_samples > 1 (greedy when
                n_samples == 1).
            max_pixels / fps / audio_max_seconds: asymmetric video/audio
                budgets for the teacher pass. None = inherit from env vars /
                generator defaults.

        Returns:
            - n_samples == 1:  list[str | None] (one completion per example)
            - n_samples >  1:  list[list[str] | None] (N completions each)
        """
        if not examples:
            return []

        n_samples = max(1, int(n_samples))
        do_sample = n_samples > 1

        tasks: list[dict] = []
        valid_idx: list[int] = []
        for i, (ex, qs) in enumerate(zip(examples, questions_per_example)):
            video_path = ex.video
            if not isinstance(video_path, str) or not os.path.isfile(video_path):
                continue
            q_block = "\n".join(f"Q{j+1}: {q}" for j, q in enumerate(qs))
            user_text = self._teacher_qa_prompt.format(questions=q_block)
            task: dict = {
                "idx": len(tasks),
                "video_path": video_path,
                "user_text": user_text,
                "max_new_tokens": max_tokens,
                "min_new_tokens": 1,
                "do_sample": do_sample,
                "temperature": temperature if do_sample else 0.0,
                "top_p": top_p if do_sample else 1.0,
                "n_samples": 1,
            }
            if max_pixels is not None:
                task["max_pixels"] = int(max_pixels)
            if fps is not None:
                task["fps"] = float(fps)
            if audio_max_seconds is not None:
                task["audio_max_seconds"] = float(audio_max_seconds)
            tasks.append(task)
            valid_idx.append(i)

        logger.info(
            "[vLLM-DP] generate_teacher_qa on %d examples / %d GPUs "
            "(n_samples=%d, max_pixels=%s, fps=%s) ...",
            len(tasks), min(self._num_gpus, len(tasks)),
            n_samples, max_pixels, fps,
        )
        t0 = time.time()
        results: list[Any] = [None] * len(examples)
        if n_samples == 1:
            raw = self._run_parallel(tasks, desc="teacher_qa")
            for k, vi in enumerate(valid_idx):
                results[vi] = raw[k] if k < len(raw) else None
        else:
            passes = []
            for sample in range(n_samples):
                pass_tasks = tasks
                if getattr(self.cfg.decoupled, "independent_qa_votes", True):
                    pass_tasks = [
                        dict(task, sampling_seed=1729 + sample * 1000003 + task["idx"])
                        for task in tasks
                    ]
                passes.append(self._run_parallel(pass_tasks, desc=f"teacher_qa_sample_{sample+1}"))
            for k, vi in enumerate(valid_idx):
                results[vi] = [(raw[k] or "") if k < len(raw) else "" for raw in passes]
        logger.info("[vLLM-DP] teacher_qa done in %.1fs", time.time() - t0)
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
        """Run teacher caption revision.

        Asymmetric kwargs (``max_pixels`` / ``fps`` / ``audio_max_seconds``)
        let the revision pass see the video at a higher budget than the
        student caption pass, giving the teacher genuinely more information
        even though it's the same base model.
        """
        if not examples:
            return []

        from .data import REVISION_PROMPT as _REV_TMPL  # noqa: PLC0415

        tasks: list[dict] = []
        valid_idx: list[int] = []
        for i, (ex, cap, qa_res) in enumerate(
            zip(examples, student_captions, qa_results)
        ):
            video_path = ex.video
            if not isinstance(video_path, str) or not os.path.isfile(video_path):
                continue
            user_text = _REV_TMPL.format(
                student_caption=cap.strip(),
                qa_results=qa_res.strip(),
            )
            task: dict = {
                "idx": len(tasks),
                "video_path": video_path,
                "user_text": user_text,
                "max_new_tokens": max_tokens,
                "min_new_tokens": 1,
                "do_sample": False,
                "temperature": 0.0,
            }
            if max_pixels is not None:
                task["max_pixels"] = int(max_pixels)
            if fps is not None:
                task["fps"] = float(fps)
            if audio_max_seconds is not None:
                task["audio_max_seconds"] = float(audio_max_seconds)
            tasks.append(task)
            valid_idx.append(i)

        logger.info("[vLLM-DP] generate_teacher_revisions on %d examples / %d GPUs ...",
                    len(tasks), min(self._num_gpus, len(tasks)))
        t0 = time.time()
        raw = self._run_parallel(tasks, desc="revisions")
        logger.info("[vLLM-DP] revisions done in %.1fs", time.time() - t0)

        results: list[str | None] = [None] * len(examples)
        for k, vi in enumerate(valid_idx):
            results[vi] = raw[k] if k < len(raw) else None
        return results

    def generate_questions(
        self,
        captions: list[str],
        *,
        num_questions: int = 10,
        max_tokens: int = DEFAULT_PHASE_A_MAX_NEW_TOKENS,
    ) -> list[str]:
        """Text-only QGen — no video, no audio."""
        if not captions:
            return []

        from .qgen import _QGEN_SYSTEM, _target_dim_sequence  # noqa: PLC0415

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

        tasks: list[dict] = []
        for i, cap in enumerate(captions):
            user_text = user_prefix.format(
                cap=cap.strip(), n=num_questions, dims=dim_list_str,
            )
            tasks.append({
                "idx": i,
                "video_path": None,
                "user_text": user_text,
                "system_prompt": system,
                "max_new_tokens": max_tokens,
                "min_new_tokens": 1,
                "do_sample": False,
                "temperature": 0.0,
            })

        logger.info("[vLLM-DP] generate_questions on %d captions / %d GPUs ...",
                    len(tasks), min(self._num_gpus, len(tasks)))
        t0 = time.time()
        raw = self._run_parallel(tasks, desc="qgen")
        logger.info("[vLLM-DP] qgen done in %.1fs", time.time() - t0)

        return [(o or "") for o in raw]

    def generate_questions_from_video(
        self,
        examples: list,
        target_dims_per_example: list[list[str]],
        *,
        avoid_questions_per_example: list[list[str]] | None = None,
        max_tokens: int = DEFAULT_PHASE_A_MAX_NEW_TOKENS,
        max_pixels: int | None = None,
        fps: float | None = None,
        audio_max_seconds: float | None = None,
    ) -> list[str | None]:
        """Video-grounded QGen — the model SEES the video and outputs a
        per-line ``[<dim>] question?`` block for the requested dim sequence.

        Used by Video-QA-stream re-asking: dims whose caption-grounded
        votes had low agreement get re-asked with the video itself in
        context. ``avoid_questions_per_example[i]`` (optional) is a
        negative-prompt list — questions already asked from caption that
        the new questions must not duplicate semantically.

        Returns one raw text per example (None if video missing).
        """
        if not examples:
            return []

        from .qgen import _QGEN_SYSTEM_VIDEO  # noqa: PLC0415

        if avoid_questions_per_example is None:
            avoid_questions_per_example = [[] for _ in examples]

        tasks: list[dict] = []
        valid_idx: list[int] = []
        for i, (ex, dims, avoid_qs) in enumerate(
            zip(examples, target_dims_per_example, avoid_questions_per_example)
        ):
            video_path = ex.video
            if not isinstance(video_path, str) or not os.path.isfile(video_path):
                continue
            n = len(dims)
            if n <= 0:
                continue

            system = _QGEN_SYSTEM_VIDEO.format(n=n)
            dim_list_str = ", ".join(dims)

            avoid_block = ""
            if avoid_qs:
                avoid_lines = "\n".join(
                    f"  - {q.strip()}" for q in avoid_qs if q and q.strip()
                )
                if avoid_lines:
                    avoid_block = (
                        "\nQuestions ALREADY asked about this video — do NOT "
                        "repeat or paraphrase any of these:\n"
                        f"{avoid_lines}\n"
                    )

            user_text = (
                f"Watch the attached video carefully (visuals AND audio).{avoid_block}\n"
                f"Produce EXACTLY {n} questions, one per line, strictly following "
                f"the system-prompt format. The dimension of line i MUST be: "
                f"{dim_list_str}. Each question must reference observable "
                f"details from THIS specific video. No preamble, no numbering."
            )

            task: dict = {
                "idx": len(tasks),
                "video_path": video_path,
                "user_text": user_text,
                "system_prompt": system,
                "max_new_tokens": max_tokens,
                "min_new_tokens": 1,
                "do_sample": False,
                "temperature": 0.0,
            }
            if max_pixels is not None:
                task["max_pixels"] = int(max_pixels)
            if fps is not None:
                task["fps"] = float(fps)
            if audio_max_seconds is not None:
                task["audio_max_seconds"] = float(audio_max_seconds)
            tasks.append(task)
            valid_idx.append(i)

        if not tasks:
            return [None] * len(examples)

        logger.info(
            "[vLLM-DP] generate_questions_from_video on %d examples / %d GPUs ...",
            len(tasks), min(self._num_gpus, len(tasks)),
        )
        t0 = time.time()
        raw = self._run_parallel(tasks, desc="qgen_video")
        logger.info("[vLLM-DP] qgen_video done in %.1fs", time.time() - t0)

        results: list[str | None] = [None] * len(examples)
        for k, vi in enumerate(valid_idx):
            results[vi] = raw[k] if k < len(raw) else None
        return results
