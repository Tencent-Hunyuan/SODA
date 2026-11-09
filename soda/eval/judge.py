"""OpenAI-compatible endpoint shared by the LLM-judge scorers.

Configure via environment variables:

  JUDGE_BASE_URL  Base URL of any OpenAI-compatible Chat Completions API.
                  Default: https://api.openai.com/v1
                  Gemini:  https://generativelanguage.googleapis.com/v1beta/openai
  JUDGE_API_KEY   API key for that endpoint (falls back to OPENAI_API_KEY).
  JUDGE_EXTRA_BODY  Optional JSON object merged into every request body,
                  e.g. '{"thinking": {"type": "disabled"}}' for Doubao.

The ``--judge`` flag of each scorer is passed through verbatim as the
``model`` field (e.g. ``gemini-2.5-pro``, ``gpt-4o-2024-05-13``).
"""
from __future__ import annotations

import json
import os
import sys

DEFAULT_BASE_URL = "https://api.openai.com/v1"


def chat_completions_url() -> str:
    base = os.environ.get("JUDGE_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    return base + "/chat/completions"


def api_key() -> str:
    return os.environ.get("JUDGE_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""


def auth_headers() -> dict:
    return {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key()}",
    }


def extra_body() -> dict:
    raw = os.environ.get("JUDGE_EXTRA_BODY", "").strip()
    return json.loads(raw) if raw else {}


def require_api_key() -> None:
    if not api_key():
        print("ERROR: set JUDGE_API_KEY (or OPENAI_API_KEY) for the LLM judge; "
              "set JUDGE_BASE_URL to use a non-OpenAI endpoint.")
        sys.exit(1)
