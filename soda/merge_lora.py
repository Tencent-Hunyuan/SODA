"""Merge a LoRA adapter into the base model and save as a full checkpoint.

Usage::

    python3 soda/merge_lora.py \
        --base_model Qwen/Qwen2.5-Omni-7B \
        --lora outputs/soda/round_2/v0-xxxx/checkpoint-xxx \
        --output_dir outputs/soda/round_2/merged
"""
from __future__ import annotations

import argparse
import os
import shutil

import torch
from peft import PeftModel
from transformers import AutoConfig, AutoProcessor


def _load_base_model(base_model: str):
    """Load the base model with the correct Omni class for its architecture."""
    cfg = AutoConfig.from_pretrained(base_model, trust_remote_code=True)
    mt = (getattr(cfg, "model_type", "") or "").lower()
    archs = [a.lower() for a in (getattr(cfg, "architectures", None) or [])]

    is_qwen3_omni = ("qwen3_omni" in mt) or any("qwen3" in a and "omni" in a for a in archs)
    if is_qwen3_omni:
        try:
            from transformers import Qwen3OmniMoeForConditionalGeneration as _M  # noqa: PLC0415
        except ImportError:
            from transformers import Qwen3OmniForConditionalGeneration as _M  # type: ignore  # noqa: PLC0415
        return _M.from_pretrained(base_model, torch_dtype=torch.bfloat16, trust_remote_code=True)

    try:
        from transformers import Qwen2_5OmniForConditionalGeneration as _M  # noqa: PLC0415
    except ImportError:
        from transformers import Qwen2_5OmniModel as _M  # type: ignore  # noqa: PLC0415
    return _M.from_pretrained(base_model, torch_dtype=torch.bfloat16, trust_remote_code=True)


def main():
    parser = argparse.ArgumentParser(description="Merge LoRA adapter into base model.")
    parser.add_argument("--base_model", required=True, help="Path to base model")
    parser.add_argument("--lora", required=True, help="Path to LoRA adapter checkpoint")
    parser.add_argument("--output_dir", required=True, help="Output directory for merged model")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"[merge] Loading base model from {args.base_model} ...")
    model = _load_base_model(args.base_model)

    print(f"[merge] Loading LoRA adapter from {args.lora} ...")
    model = PeftModel.from_pretrained(model, args.lora)

    print("[merge] Merging LoRA weights ...")
    model = model.merge_and_unload()

    print(f"[merge] Saving merged model to {args.output_dir} ...")
    model.save_pretrained(args.output_dir, safe_serialization=True)

    print(f"[merge] Saving processor/tokenizer ...")
    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)
    processor.save_pretrained(args.output_dir)

    # Copy additional files needed for inference (configs, speaker dict, etc.)
    # NOTE: AutoProcessor.save_pretrained() does NOT always emit
    # video_preprocessor_config.json / chat_template.json for Qwen2.5-Omni.
    # Without video_preprocessor_config.json, processor(..., videos=...) crashes
    # with "string indices must be integers, not 'str'" inside HF.
    extra_files = [
        "generation_config.json", "config.json", "spk_dict.pt",
        "video_preprocessor_config.json", "preprocessor_config.json",
        "chat_template.json",
    ]
    for fname in extra_files:
        src = os.path.join(args.base_model, fname)
        dst = os.path.join(args.output_dir, fname)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)
            print(f"[merge] Copied {fname}")

    print(f"[merge] Done! Merged model saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
