"""HuggingFace transformers offline batch generation backend for Phase A.

Alternative to ``vllm_backend.py``: uses native HuggingFace ``model.generate()``
with data-parallel inference across multiple GPUs. Each GPU loads its own copy
of the model and processes 1/N of the data (chunk-based parallelism).

This avoids vLLM altogether — useful when vLLM has compatibility issues with
specific model architectures (e.g. Qwen2.5-Omni).

CRITICAL design notes
---------------------
* Do NOT ``import torch`` at module top level. Doing so would initialise CUDA
  in the parent process; the ``spawn``-ed children inherit that state and
  ``CUDA_VISIBLE_DEVICES`` set inside the child is silently ignored — every
  worker would land on GPU 0 and OOM. All torch / transformers / qwen_omni
  imports MUST happen INSIDE the worker function, after CUDA_VISIBLE_DEVICES
  is set.
* Use stdlib ``multiprocessing`` (not ``torch.multiprocessing``) for the same
  reason — ``torch.multiprocessing`` triggers a torch import.
"""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
import tempfile
import time
from typing import TYPE_CHECKING, Any

# CRITICAL: do NOT ``from .data import ...`` at module level.
# ``data.py`` has ``from torch.utils.data import Dataset`` which triggers
# ``import torch`` and initialises CUDA *before* the spawned worker can set
# ``CUDA_VISIBLE_DEVICES`` — every worker then lands on GPU 0 and OOMs.
# Import inside HFGenerator methods instead (main-process only).

from .config import DEFAULT_PHASE_A_MAX_NEW_TOKENS

if TYPE_CHECKING:
    from .data import VideoQAExample

logger = logging.getLogger(__name__)

_DEFAULT_SYSTEM = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba "
    "Group, capable of perceiving auditory and visual inputs, as well as "
    "generating text and speech."
)

from .data import CAPTION_INSTRUCTION as _CAPTION_PROMPT  # noqa: E402

_NOISY_LOGGERS = (
    "qwen_omni_utils", "qwen_vl_utils", "torchvision", "av",
    "transformers", "accelerate", "torch", "PIL",
    "urllib3", "filelock", "fsspec",
)


def _silence_in_worker() -> None:
    import warnings
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    logging.disable(logging.WARNING)


def _patch_qwen2vl_image_processor():
    """Fix ``Qwen2VLImageProcessorFast`` in transformers ~4.57.

    In some 4.5x versions ``min_pixels`` / ``max_pixels`` are defined as
    read-only properties on the class, but the ``__init__`` chain calls
    ``setattr(self, "min_pixels", value)`` and crashes with
    ``AttributeError: property … has no setter``.

    The fix: replace the read-only property with a regular descriptor that
    has *both* a getter and a setter, so ``__init__`` can write and later
    reads still work. Runs once per worker process (idempotent).
    """
    try:
        from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import (
            Qwen2VLImageProcessorFast,
        )
    except ImportError:
        return

    for attr in ("min_pixels", "max_pixels"):
        cls_attr = getattr(Qwen2VLImageProcessorFast, attr, None)
        if not isinstance(cls_attr, property):
            continue
        if cls_attr.fset is not None:
            continue
        # Wrap the existing getter with a setter that stores in the instance
        # dict (which then shadows the property on the next read via normal
        # MRO). This mirrors what transformers itself does in newer versions.
        old_fget = cls_attr.fget

        def _make_prop(fget, name):
            def _getter(self):
                # Instance dict takes priority (set by __init__).
                if name in self.__dict__:
                    return self.__dict__[name]
                return fget(self)

            def _setter(self, value):
                self.__dict__[name] = value

            return property(_getter, _setter)

        setattr(Qwen2VLImageProcessorFast, attr, _make_prop(old_fget, attr))

    # Same for the non-fast variant.
    try:
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
            Qwen2VLImageProcessor,
        )
    except ImportError:
        return
    for attr in ("min_pixels", "max_pixels"):
        cls_attr = getattr(Qwen2VLImageProcessor, attr, None)
        if not isinstance(cls_attr, property):
            continue
        if cls_attr.fset is not None:
            continue
        old_fget = cls_attr.fget

        def _make_prop2(fget, name):
            def _getter(self):
                if name in self.__dict__:
                    return self.__dict__[name]
                return fget(self)

            def _setter(self, value):
                self.__dict__[name] = value

            return property(_getter, _setter)

        setattr(Qwen2VLImageProcessor, attr, _make_prop2(old_fget, attr))


# -----------------------------------------------------------------------
# Worker: one GPU, one chunk
# -----------------------------------------------------------------------

def _worker(
    gpu_id: int,
    ckpt: str,
    lora_path: str | None,
    use_audio: bool,
    tasks: list[dict],
    out_path: str,
    counter,
    error_counter,
    seed: int = 0,
):
    """Run inference on a single GPU for a subset of tasks.

    Each task has the shape::

        {
            "idx": int,                # global ordering index
            "video_path": str | None,  # None => text-only
            "user_text": str,
            "system_prompt": str | None,
            "max_new_tokens": int,
            "min_new_tokens": int,
            "do_sample": bool,
            "temperature": float,
        }
    """
    # CRITICAL: set CUDA_VISIBLE_DEVICES *before* any torch / transformers
    # import. The parent process (prepare_swift_data) imports transformers
    # at module top to install tokenizer/image-processor compat patches,
    # which initialises NVML/CUDA runtime. Children inherit that state, so
    # ``device_map="auto"`` would still see ALL 8 GPUs and split the model
    # across every card → 4 workers per GPU stacking 19 GiB each → OOM
    # (exactly what we saw in the log). Two-pronged fix:
    #   (1) re-export CUDA_VISIBLE_DEVICES so any *new* CUDA init in this
    #       child only sees one GPU (cuda:0 inside the worker == gpu_id);
    #   (2) replace device_map="auto" with an explicit single-device load
    #       (.to("cuda:0")) so accelerate.infer_auto_device_map is bypassed
    #       entirely — even if NVML was already cached with all 8 GPUs.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    _silence_in_worker()

    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415  -- MUST stay inside worker (see module docstring)
    from qwen_omni_utils import process_mm_info  # noqa: PLC0415
    from transformers import AutoConfig, AutoProcessor  # noqa: PLC0415

    # Pick the right model class based on the checkpoint's config.json.
    # Qwen3-Omni (e.g. Qwen3-Omni-30B-A3B-Instruct) and Qwen2.5-Omni use
    # different config trees — loading a Qwen3-Omni ckpt with the
    # Qwen2_5Omni* class leaves ``config.talker_config`` as a plain dict
    # (instead of a PretrainedConfig), which then crashes inside
    # GenerationConfig.from_model_config with
    # ``AttributeError: 'dict' object has no attribute 'to_dict'``.
    _cfg = AutoConfig.from_pretrained(ckpt, trust_remote_code=True)
    _mt = (getattr(_cfg, "model_type", "") or "").lower()
    _archs = [a.lower() for a in (getattr(_cfg, "architectures", None) or [])]
    _is_qwen3_omni = (
        "qwen3_omni" in _mt
        or "qwen3-omni" in _mt
        or any("qwen3omni" in a or "qwen3_omni" in a for a in _archs)
    )

    _OmniModel = None
    if _is_qwen3_omni:
        try:
            from transformers import (  # noqa: PLC0415
                Qwen3OmniMoeForConditionalGeneration as _OmniModel,
            )
        except ImportError:
            try:
                from transformers import (  # noqa: PLC0415
                    Qwen3OmniForConditionalGeneration as _OmniModel,
                )
            except ImportError:
                _OmniModel = None
    if _OmniModel is None:
        try:
            from transformers import (  # noqa: PLC0415
                Qwen2_5OmniForConditionalGeneration as _OmniModel,
            )
        except ImportError:
            from transformers import Qwen2_5OmniModel as _OmniModel  # type: ignore  # noqa: PLC0415

    _patch_qwen2vl_image_processor()

    torch.manual_seed(seed)
    np.random.seed(seed)

    processor = AutoProcessor.from_pretrained(ckpt, trust_remote_code=True)
    # Pin the entire model to a single GPU. Using ``device_map={"": "cuda:0"}``
    # tells accelerate to put EVERY submodule on cuda:0 of *this worker*
    # (which after CUDA_VISIBLE_DEVICES=str(gpu_id) is the physical GPU
    # ``gpu_id``). Crucially, this bypasses ``infer_auto_device_map``, so the
    # model is never sharded across multiple GPUs — fixing the OOM where
    # 4-5 workers were each splitting the 7B model and stacking shards on
    # GPU 0 (Process X has 19.12 GiB | Y has 19.12 GiB | ... all on GPU 0).
    model = _OmniModel.from_pretrained(
        ckpt,
        config=_cfg,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map={"": "cuda:0"},
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )

    if lora_path:
        try:
            from peft import PeftModel  # noqa: PLC0415
            model = PeftModel.from_pretrained(model, lora_path)
            if hasattr(model, "merge_and_unload"):
                model = model.merge_and_unload()
        except Exception as e:
            print(f"[GPU {gpu_id}] WARNING: failed to load LoRA from {lora_path}: {e}")

    model.eval()
    if hasattr(model, "disable_talker"):
        try:
            model.disable_talker()
        except Exception:
            pass

    out_f = open(out_path, "w", encoding="utf-8")
    first_error_logged = False

    for task in tasks:
        video_path = task.get("video_path")
        user_text = task["user_text"]
        sys_prompt = task.get("system_prompt") or _DEFAULT_SYSTEM
        max_new = int(task.get("max_new_tokens", DEFAULT_PHASE_A_MAX_NEW_TOKENS))
        min_new = int(task.get("min_new_tokens", 1))
        do_sample = bool(task.get("do_sample", False))
        temperature = float(task.get("temperature", 0.0))

        if "sampling_seed" in task:
            torch.manual_seed(int(task["sampling_seed"]))
            np.random.seed(int(task["sampling_seed"]))

        result_text: str | None = None
        try:
            if video_path:
                # Pass fps / max_frames /
                # max_pixels explicitly on the video content item so
                # qwen_omni_utils.fetch_video uses these instead of falling
                # back to env-var defaults (which differ across versions).
                # Values come from the same env vars the vLLM backend reads
                # (set by scripts/train.sh).
                _fps = float(os.environ.get("VIDEO_FPS", "1.0"))
                _max_frames = int(os.environ.get("FPS_MAX_FRAMES", "100"))
                _max_pixels = int(os.environ.get("VIDEO_MAX_PIXELS", "151200"))
                content_parts = [
                    {
                        "type": "video",
                        "video": video_path,
                        "fps": _fps,
                        "max_frames": _max_frames,
                        "max_pixels": _max_pixels,
                    },
                    {"type": "text", "text": user_text},
                ]
            else:
                content_parts = [{"type": "text", "text": user_text}]

            # apply_chat_template accepts plain string content for system,
            # but process_mm_info iterates over content items and crashes
            # if content is a string. Use list format uniformly.
            messages = [
                {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
                {"role": "user", "content": content_parts},
            ]

            # process_mm_info needs the list-of-dict content format.
            # apply_chat_template also accepts it (the template renders
            # each {"type":"text","text":"..."} item inline).
            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )

            if video_path:
                audios, images, videos = process_mm_info(
                    messages, use_audio_in_video=use_audio,
                )
                audio_max_seconds = task.get("audio_max_seconds", 0.0)
                if use_audio and audios is not None and audio_max_seconds > 0:
                    # qwen_omni_utils decodes mono waveforms at 16 kHz.
                    max_samples = int(audio_max_seconds * 16000)
                    audios = [waveform[:max_samples] for waveform in audios]
                inputs = processor(
                    text=text, audio=audios, images=images, videos=videos,
                    return_tensors="pt", padding=True,
                    use_audio_in_video=use_audio,
                )
            else:
                inputs = processor(
                    text=text, return_tensors="pt", padding=True,
                )
            inputs = inputs.to(model.device)

            # Cast floating-point tensors (audio input_features, pixel values, ...)
            # to the model's dtype. Qwen3-Omni-MoE's audio_tower / vision_tower are
            # in bf16 but the processor returns fp32 features; without this cast the
            # first conv layer crashes with:
            #   RuntimeError: Input type (float) and bias type (c10::BFloat16) should be the same
            # Integer tensors (input_ids, attention_mask, feature_attention_mask, ...)
            # MUST stay in their original dtype, so we only touch floats.
            _model_dtype = getattr(model, "dtype", None) or next(model.parameters()).dtype
            for _k, _v in list(inputs.items()):
                if isinstance(_v, torch.Tensor) and _v.is_floating_point() and _v.dtype != _model_dtype:
                    inputs[_k] = _v.to(_model_dtype)

            gen_kwargs: dict[str, Any] = {
                # Omni routes this argument directly to the text generator.
                "thinker_max_new_tokens": max_new,
                "min_new_tokens": max(1, min_new),
                "return_audio": False,
            }
            if video_path:
                gen_kwargs["use_audio_in_video"] = use_audio
            if do_sample and temperature > 0:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = 0.95
                gen_kwargs["top_k"] = 20
            else:
                gen_kwargs["do_sample"] = False

            with torch.no_grad():
                generated_ids = model.generate(**inputs, **gen_kwargs)

            if isinstance(generated_ids, tuple):  # Qwen3-Omni returns (token IDs, audio).
                generated_ids = generated_ids[0]
            trimmed = [
                out[len(inp):]
                for inp, out in zip(inputs.input_ids, generated_ids)
            ]
            result_text = processor.batch_decode(
                trimmed, skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]
            if result_text is not None:
                result_text = result_text.strip()
        except Exception as e:
            err_msg = f"{type(e).__name__}: {e}"
            if not first_error_logged:
                import traceback as _tb
                print(f"[GPU {gpu_id}] FIRST ERROR (full traceback):\n"
                      f"{_tb.format_exc()}")
                first_error_logged = True
            print(f"[GPU {gpu_id}] task idx={task['idx']} failed: {err_msg}")
            with error_counter.get_lock():
                error_counter.value += 1
            result_text = None

        out_f.write(json.dumps(
            {"idx": task["idx"], "output": result_text},
            ensure_ascii=False,
        ) + "\n")
        out_f.flush()

        with counter.get_lock():
            counter.value += 1

    out_f.close()


# -----------------------------------------------------------------------
# Public API
# -----------------------------------------------------------------------

class HFGenerator:
    """HuggingFace transformers backend with multi-GPU data parallelism.

    Splits work into ``num_gpus`` chunks (round-robin) and spawns one process
    per GPU.  Each process loads its own model copy and processes its chunk
    independently.  Results are collected via temp JSONL files; a shared
    counter drives a single tqdm bar in the main process.
    """

    def __init__(self, cfg, num_gpus: int = 8):
        self.cfg = cfg
        self._model_path = cfg.backbone.model_name_or_path
        self._dtype_str = cfg.backbone.dtype
        data_cfg = cfg.data
        self._use_audio = bool(getattr(data_cfg, "use_audio_in_video", False))
        self._lora_path = getattr(cfg.decoupled, "vllm_lora_path", None)

        from .data import TEACHER_QA_PROMPT
        self._caption_prompt = _CAPTION_PROMPT
        self._teacher_qa_prompt = TEACHER_QA_PROMPT

        # Frame / pixel budget is controlled by FPS_MAX_FRAMES and
        # VIDEO_MAX_PIXELS env vars (set by scripts/train.sh), which
        # qwen_omni_utils.fetch_video reads internally — same as the
        # vLLM backend path.

        # Resolve visible GPUs (respects an outer CUDA_VISIBLE_DEVICES).
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if visible:
            avail = [int(g) for g in visible.split(",") if g.strip()]
        else:
            avail = list(range(num_gpus))
        self._gpu_ids = avail[:num_gpus]
        self._num_gpus = len(self._gpu_ids)
        if self._num_gpus == 0:
            raise RuntimeError("HFGenerator: no visible GPUs available.")

    def shutdown(self):
        """No persistent resources to free (each worker cleans up on exit)."""

    # ------------------------------------------------------------------
    # Internal: dispatch tasks across GPUs
    # ------------------------------------------------------------------

    def _run_parallel(self, tasks: list[dict], desc: str) -> list[str | None]:
        if not tasks:
            return []

        n_workers = min(self._num_gpus, len(tasks))
        gpu_ids = self._gpu_ids[:n_workers]

        chunks: list[list[dict]] = [[] for _ in range(n_workers)]
        for i, t in enumerate(tasks):
            if t.get("video_path") and t.get("audio_max_seconds") is None:
                t = {**t, "audio_max_seconds": self.cfg.data.audio_max_seconds}
            chunks[i % n_workers].append(t)

        ctx = mp.get_context("spawn")
        counter = ctx.Value("i", 0)
        error_counter = ctx.Value("i", 0)

        tmp_dir = tempfile.mkdtemp(prefix="hf_gen_")
        tmp_paths = [os.path.join(tmp_dir, f"chunk_{i}.jsonl") for i in range(n_workers)]
        procs = []

        # CRITICAL: ``os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)`` set
        # *inside* _worker is too late — multiprocessing's spawn bootstrap
        # imports torch/transformers (via cloudpickle / reducers) BEFORE
        # _worker is called, by which point CUDA runtime is already cached
        # with all 8 GPUs visible (which is exactly what the OOM log shows:
        # 8 workers each loading the full 7B model onto GPU 0).
        #
        # Fix: set CUDA_VISIBLE_DEVICES in the *parent* shell-env right
        # before each ctx.Process() call. spawn dumps the parent's env into
        # the child Python interpreter's startup, so the child sees the
        # restricted device list from process start, before any torch import.
        # We restore the parent env afterwards so subsequent spawns get
        # their own GPU. This mirrors what torch.multiprocessing.spawn
        # does internally for distributed launches.
        prev_cuda_env = os.environ.get("CUDA_VISIBLE_DEVICES", None)
        try:
            for i, (gpu_id, chunk) in enumerate(zip(gpu_ids, chunks)):
                if not chunk:
                    continue
                os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
                p = ctx.Process(
                    target=_worker,
                    args=(
                        gpu_id, self._model_path, self._lora_path,
                        self._use_audio,
                        chunk, tmp_paths[i], counter, error_counter,
                    ),
                )
                p.start()
                procs.append(p)
        finally:
            # Restore parent env so the main process retains full GPU view.
            if prev_cuda_env is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = prev_cuda_env

        # Aggregate progress from all workers into one tqdm bar.
        from tqdm.auto import tqdm  # noqa: PLC0415
        total = len(tasks)
        pbar = tqdm(total=total, desc=f"{desc} ({n_workers} GPUs)", ncols=100)
        last = 0

        # Optional sidecar progress file for distributed cross-node progress
        # aggregation (e.g. watch_phase_a_progress.py). When the env var
        # ``HF_PROGRESS_FILE`` is set, we append one line per completed task.
        # Watcher counts lines across all nodes to render a smooth global bar.
        progress_path = os.environ.get("HF_PROGRESS_FILE", "")
        progress_fp = None
        if progress_path:
            try:
                os.makedirs(os.path.dirname(progress_path) or ".", exist_ok=True)
                # Only the captions stage should populate the watched file;
                # other stages (teacher_qa/revisions/qgen) get suffixed paths
                # so they don't pollute the global counter.
                if desc != "captions":
                    progress_path = f"{progress_path}.{desc}"
                # Truncate at start of stage so reruns don't double count.
                progress_fp = open(progress_path, "w", encoding="utf-8", buffering=1)
            except OSError:
                progress_fp = None

        try:
            while any(p.is_alive() for p in procs):
                time.sleep(0.5)
                cur = counter.value
                if cur > last:
                    delta = cur - last
                    pbar.update(delta)
                    if progress_fp is not None:
                        for _ in range(delta):
                            progress_fp.write("1\n")
                        progress_fp.flush()
                    last = cur
            cur = counter.value
            if cur > last:
                delta = cur - last
                pbar.update(delta)
                if progress_fp is not None:
                    for _ in range(delta):
                        progress_fp.write("1\n")
                    progress_fp.flush()
        finally:
            pbar.close()
            if progress_fp is not None:
                try:
                    progress_fp.close()
                except OSError:
                    pass

        for p in procs:
            p.join()

        # Collect results from all chunks (workers wrote interleaved order
        # because of round-robin chunking — sort by idx restores alignment).
        all_results: dict[int, str | None] = {}
        for tp in tmp_paths:
            if not os.path.exists(tp):
                continue
            with open(tp, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    item = json.loads(line)
                    all_results[item["idx"]] = item["output"]
            try:
                os.remove(tp)
            except OSError:
                pass
        try:
            os.rmdir(tmp_dir)
        except OSError:
            pass

        n_err = error_counter.value
        if n_err:
            logger.warning("[HF] %d/%d tasks failed during %s", n_err, total, desc)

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

        logger.info(
            "[HF] Generating captions for %d examples across %d GPUs ...",
            len(tasks), min(self._num_gpus, len(tasks)),
        )
        t0 = time.time()
        raw = self._run_parallel(tasks, desc="captions")
        logger.info("[HF] Captions done in %.1fs", time.time() - t0)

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
        top_p: float = 0.9,
        max_pixels: int | None = None,
        fps: float | None = None,
        audio_max_seconds: float | None = None,
    ) -> "list[Any]":
        """Run teacher Q&A.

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
            tasks.append({
                "idx": len(tasks),
                "video_path": video_path,
                "user_text": user_text,
                "max_new_tokens": max_tokens,
                "min_new_tokens": 1,
                "do_sample": do_sample,
                "temperature": temperature if do_sample else 0.0,
                "top_p": top_p if do_sample else 1.0,
                "audio_max_seconds": audio_max_seconds,
            })
            valid_idx.append(i)

        logger.info(
            "[HF] Teacher QA for %d examples across %d GPUs (n_samples=%d) ...",
            len(tasks), min(self._num_gpus, len(tasks)), n_samples,
        )
        t0 = time.time()

        if n_samples == 1:
            # Single greedy pass
            raw = self._run_parallel(tasks, desc="teacher_qa")
            logger.info("[HF] Teacher QA done in %.1fs", time.time() - t0)

            results: list[str | None] = [None] * len(examples)
            for k, vi in enumerate(valid_idx):
                results[vi] = raw[k] if k < len(raw) else None
            return results
        else:
            # Multi-sample: run N passes and aggregate per-example
            all_passes: list[list[str | None]] = []
            for s in range(n_samples):
                if getattr(self.cfg.decoupled, "independent_qa_votes", True):
                    for task in tasks:
                        task["sampling_seed"] = 1729 + s * 1000003 + task["idx"]
                raw = self._run_parallel(
                    tasks, desc=f"teacher_qa_sample_{s+1}",
                )
                all_passes.append(raw)
            logger.info(
                "[HF] Teacher QA (%d samples × %d examples) done in %.1fs",
                n_samples, len(tasks), time.time() - t0,
            )

            # Reshape: per-example list of N samples
            results_multi: list[list[str] | None] = [None] * len(examples)
            for k, vi in enumerate(valid_idx):
                samples = []
                for s in range(n_samples):
                    val = all_passes[s][k] if k < len(all_passes[s]) else None
                    samples.append(val if val is not None else "")
                results_multi[vi] = samples
            return results_multi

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
            tasks.append({
                "idx": len(tasks),
                "video_path": video_path,
                "user_text": user_text,
                "max_new_tokens": max_tokens,
                "min_new_tokens": 1,
                "do_sample": False,
                "temperature": 0.0,
                "audio_max_seconds": audio_max_seconds,
            })
            valid_idx.append(i)

        logger.info(
            "[HF] Teacher revisions for %d examples across %d GPUs ...",
            len(tasks), min(self._num_gpus, len(tasks)),
        )
        t0 = time.time()
        raw = self._run_parallel(tasks, desc="revisions")
        logger.info("[HF] Revisions done in %.1fs", time.time() - t0)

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
        """Text-only question generation from captions."""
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

        logger.info(
            "[HF] Question generation for %d captions across %d GPUs ...",
            len(tasks), min(self._num_gpus, len(tasks)),
        )
        t0 = time.time()
        raw = self._run_parallel(tasks, desc="qgen")
        logger.info("[HF] QGen done in %.1fs", time.time() - t0)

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
        """Video-grounded QGen — model SEES the video and outputs `[<dim>] q?`
        lines. See vllm_dp_backend.generate_questions_from_video for full
        contract. Used by Video-QA-stream re-asking.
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
            "[HF] generate_questions_from_video for %d examples across %d GPUs ...",
            len(tasks), min(self._num_gpus, len(tasks)),
        )
        t0 = time.time()
        raw = self._run_parallel(tasks, desc="qgen_video")
        logger.info("[HF] qgen_video done in %.1fs", time.time() - t0)

        results: list[str | None] = [None] * len(examples)
        for k, vi in enumerate(valid_idx):
            results[vi] = raw[k] if k < len(raw) else None
        return results
