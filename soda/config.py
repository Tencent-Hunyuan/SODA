"""Configuration dataclasses for SODA Phase A generation.

All parameters are set via CLI flags in ``scripts/train.sh`` →
``soda.prepare_swift_data``. No YAML files involved.
"""

from __future__ import annotations

from dataclasses import dataclass, field


DEFAULT_AUDIO_MAX_SECONDS = 240.0
DEFAULT_PHASE_A_MAX_NEW_TOKENS = 4096


@dataclass
class BackboneConfig:
    """Backbone model & processor settings."""

    model_name_or_path: str = "Qwen/Qwen2.5-Omni-7B"
    revision: str | None = None
    trust_remote_code: bool = True
    dtype: str = "bfloat16"
    attn_implementation: str | None = "flash_attention_2"
    load_in_4bit: bool = False
    gradient_checkpointing: bool = True


@dataclass
class LoRAConfig:
    r: int = 64
    alpha: int = 128
    dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    bias: str = "none"
    include_vision_projection: bool = False
    freeze_modules: tuple[str, ...] = ("visual", "audio_tower")


@dataclass
class DataConfig:
    """Input dataset contract."""

    dataset_name: str | None = None
    dataset_config: str | None = None
    dataset_split: str = "train"
    jsonl_path: str | None = None
    video_cache_dir: str | None = None
    max_frames: int = 100
    fps: float = 1.0
    max_pixels: int = 360 * 420
    max_prompt_tokens: int = 4096
    max_answer_tokens: int = 128
    max_caption_tokens: int = DEFAULT_PHASE_A_MAX_NEW_TOKENS
    use_audio_in_video: bool = True
    audio_sample_rate: int = 16000
    audio_max_seconds: float = DEFAULT_AUDIO_MAX_SECONDS  # 0 uses the full track.
    audio_silence_fallback_sec: float = 1.0
    question_field: str = "question"
    answer_field: str = "answer"
    video_field: str = "video"


@dataclass
class DecoupledConfig:
    """Decoupled unsupervised training — generation and training are separated.

    Phase A (generation): batch-generate captions + questions for ALL training
    examples. Teacher answers questions from video+audio, then generates revised
    captions. Results are cached in memory and optionally on disk.

    Phase B (training): forward/backward using cached captions; model.generate()
    is NEVER called during gradient steps.

    After every ``refresh_steps`` gradient steps (if freeze_teacher=false),
    Phase A re-executes with updated weights to keep captions on-policy.
    """

    # Generation pipeline
    refresh_steps: int = 50
    freeze_teacher: bool = True
    generation_batch_size: int = 4
    cache_dir: str | None = None

    # Caption generation
    caption_do_sample: bool = True
    caption_temperature: float = 0.7
    caption_min_tokens: int = 80
    teacher_max_tokens: int = DEFAULT_PHASE_A_MAX_NEW_TOKENS
    teacher_qa_max_tokens: int = DEFAULT_PHASE_A_MAX_NEW_TOKENS

    # Question generation
    questions_per_video: int = 28
    use_model_qgen: bool = True
    qgen_max_new_tokens: int = DEFAULT_PHASE_A_MAX_NEW_TOKENS

    # Self-consistency for teacher_qa (CoT + multi-sample voting).
    # n_samples=1 → greedy single-pass (legacy behaviour).
    # Agreement uses successfully parsed answers as its denominator.
    # Accepted, non-uncertain answers reach the revision prompt.
    teacher_qa_n_samples: int = 5
    independent_qa_votes: bool = True  # Assign a seed to each QA pass and example.
    teacher_qa_temperature: float = 0.7
    teacher_qa_top_p: float = 0.95
    teacher_qa_min_agreement: float = 0.6

    # Dual-stream auditing knobs.
    # qgen_mode: "both"    (default, caption-stream + video-grounded re-ask
    #                       for low-confidence dims — Video QA stream),
    #            "caption" (single-stream from caption only),
    #            "video"   (force video-grounded re-ask for ALL dims).
    qgen_mode: str = "both"
    # Pivot threshold: dims with caption-grounded vote agreement below
    # this value (or whose Q was dropped) trigger video-grounded re-ask.
    qgen_pivot_agreement: float = 0.6
    # Cap on how many low-confidence dims per video to re-ask.
    qgen_pivot_max_dims: int = 8

    # Asymmetric inference: teacher sees the video at a higher budget than
    # the student. Lets a same-weight teacher genuinely extract more
    # information without any external labels. None = inherit from
    # cfg.data defaults.
    teacher_max_pixels: int | None = 302400
    teacher_fps: float | None = 1.0
    teacher_audio_max_seconds: float | None = None
    teacher_revision_max_pixels: int | None = None
    teacher_revision_fps: float | None = None
    teacher_revision_audio_max_seconds: float | None = None

    # KL loss
    kl_temperature: float = 1.0
    use_jsd: bool = False
    jsd_beta: float = 0.5

    # Training
    epochs: int = 2
    learning_rate: float = 5e-5
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    warmup_ratio: float = 0.0
    lr_scheduler_type: str = "linear"

    # vLLM batch generation (Phase A acceleration)
    use_vllm: bool = True
    vllm_lora_path: str | None = None
    vllm_max_model_len: int = 32768
    vllm_max_num_seqs: int = 16
    vllm_gpu_memory_utilization: float = 0.8
    vllm_tensor_parallel_size: int = 1

    # vllm_dp backend: per-worker thread count for video/audio pre-decode.
    # Total concurrent decodes machine-wide = prep_threads × num_workers.
    prep_threads: int = 4


@dataclass
class SODAConfig:
    """Top-level config."""

    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    data: DataConfig = field(default_factory=DataConfig)
    decoupled: DecoupledConfig = field(default_factory=DecoupledConfig)

    output_dir: str = "./outputs"
    phase: str = "decoupled"
    seed: int = 42
    resume_from: str | None = None
    report_to: str = "tensorboard"
    logging_steps: int = 10
    save_steps: int = 500

    deepspeed: str | None = None
    ddp_find_unused_parameters: bool = True
    dataloader_num_workers: int = 4
    dataloader_pin_memory: bool = True
    dataloader_persistent_workers: bool = True

    def phase_output_dir(self) -> str:
        import os

        return os.path.join(self.output_dir, self.phase)
