"""SODA: Self-Supervised On-Policy Distillation for Omni-Modal Video Captioning.

Phase A (offline batch generation, vLLM or HF) is implemented here. Phase B
(training) is delegated to ms-swift's ``swift rlhf --rlhf_type gkd`` CLI
directly from ``scripts/train.sh``; no Python wrapper for the trainer lives
in this package.

NOTE: Do NOT add ``from .data import ...`` or anything that transitively
imports ``torch`` at this module level. ``hf_backend.py`` spawns one worker
per GPU; the spawned children re-import ``soda/__init__.py`` BEFORE the
worker function gets to set ``CUDA_VISIBLE_DEVICES``. If torch is loaded
during that init, every worker sees all GPUs and ``device_map="auto"``
piles all 8 models onto GPU 0 → OOM. Keep this file import-light.
"""
