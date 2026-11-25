# Repository conventions

- The standard vLLM-DP Phase A recipe uses five independently seeded QA passes by default.
- Keep the selected prompts, line parser, successful-answer vote denominator, agreement0.6 and frozen-teacher two-round recipe aligned unless a method change is requested.
- Phase A defaults to 4096 output tokens for every generation stage. Preserve explicit media settings when doing source cleanup.
- Phase B uses the bundled ms-swift; make training framework changes in that source and document them.
- Keep local machine addresses, credentials, logs and experiment dispatch files outside the repository.
- User-authorized model packages may live under ckpts/ locally. Keep the entire directory Git-ignored; publish weights separately on Hugging Face.
- Keep development tests and tool caches outside the release tree. Validate Python syntax and shell entry points after source changes.
- Use GPU jobs only when explicitly requested. Source cleanup and CPU checks do not launch training.
