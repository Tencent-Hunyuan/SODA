# Running and replaying evaluation

- [Per-item scoring rules, formulas and worked examples](evaluation_rules.md)
- [Exact judge prompts](evaluation_prompts.md)
- Source: `soda/eval/score_*.py`; caption batch entry: `scripts/score.sh`

## Inference and deterministic scoring

```bash
bash scripts/eval.sh --model /path/to/model --only omni_cloze,ugc_videocap,vcapsbench_omni,videohallucer,videomme_v2 --skip-score
python -m soda.eval.score_videohallucer --input /path/to/videohallucer_output.jsonl --output /path/to/videohallucer_scores.json
python -m soda.eval.score_videomme_v2 --input /path/to/videomme_v2_output.jsonl --output /path/to/videomme_v2_scores.json
```

Save the model/checkpoint identity, inference prompt, decoding parameters, actual output limit, media settings and source hashes with the inference outputs. Training Phase A output limits and benchmark inference limits are separate settings.

## Text-only API scoring

```bash
bash scripts/score.sh --config /path/to/judge.json
# Equivalent:
python -m soda.eval.score_captions --config /path/to/judge.json
```

A generic OpenAI-compatible configuration:

```json
{
  "model": "gemini-2.5-pro",
  "input_dir": "/path/to/inference/merged",
  "ugc_data_dir": "/path/to/UGC-VideoCap",
  "output_dir": "/path/to/judge-results",
  "endpoints": {"chat": "https://example.invalid/v1/chat/completions"},
  "concurrency": 16,
  "passes": 2,
  "timeout": 120,
  "cache_task_id_scope": "request",
  "cache_files": [],
  "vc_max_tokens": 8192,
  "oc_max_tokens": 8192,
  "ugc_max_tokens": 2048
}
```

Supply `JUDGE_API_KEY` through the environment. Optional `credentials_file` points to a private JSON with `api_key`; app-pair gateways use `auth_mode: "app_pair"` with private `app_id`/`app_key` or `JUDGE_APP_ID`/`JUDGE_APP_KEY`. Keep credentials and service addresses in external configuration.

Inputs are `vcapsbench_omni_output.jsonl`, `omni_cloze_output.jsonl` and `ugc_videocap_output.jsonl`. UGC also reads the six ground-truth dimension files. The batch runner imports the individual scorers' prompts, parsers and metric functions. Temperature is 0; requests use the configured output limits and `stream: false`. `task_max_tokens_overrides` maps the original request hash to a per-task output limit; a changed limit produces a new task hash. Preserve overrides in the run configuration.

### Gemini native passthrough

Set `transport: "gemini_passthrough"`, `gemini_model: "gemini-2.5-pro"` and an external `gemini_endpoint` ending in `/v1beta/models/gemini-2.5-pro:generateContent`. Supply private app-pair credentials. The Bearer query includes `provider=google`, model, `api=gemini_api`, `dev_mode=true`, timeout, `account_affinity=disable`, and a fresh random 32-character hexadecimal `cache_task_id` for every HTTP attempt. System/user text maps to `systemInstruction`/`contents`; temperature and output limits map to `generationConfig`. Thought parts are omitted before the score parser receives the answer. Response request IDs are retained.

For the other transports, `cache_task_id_scope: "request"` generates a fresh gateway ID per attempt; `task` (default) persists one per unique task in `task_cache_ids.json`. These transports place it in the JSON body. Gateway IDs and successful-result content hashes serve separate purposes. Native passthrough always generates fresh attempt IDs. HMAC data-eval routing is available through `routes` and `endpoints.data_eval`; retain its configuration with the run.

### Passes, failures and reuse

Default execution performs two passes; `passes` accepts 1 or 2. Each pass attempts every selected eligible unique request once. Successful results are reused. Concurrency is fixed, with no adaptive throttling or inline retries. HTTP 429 and other nonterminal failures remain eligible for a subsequent pass. Content-filter responses are terminal exclusions. Fresh authentication failures stop submissions. SIGTERM/SIGINT drains in-flight requests.

For explicitly requested repeated passes over all pending benchmarks:

```json
{
  "repeat_until_complete": true,
  "benchmark_order": [],
  "single_pass_order": ["omni_cloze", "ugc_videocap", "vcapsbench_omni"],
  "retry_pass_delay_seconds": 60
}
```

Here the order controls task ordering within each pass; concurrent workers can overlap benchmark boundaries. Alternatively, a nonempty `benchmark_order` completes the first pending benchmark before moving to the next. The continuous option keeps retrying nonterminal failures until completion or an external stop. Existing successful replies are preserved across passes and imported journals. An authorized retry of prior imported authentication errors uses `retry_prior_auth_errors`; fresh authentication errors still stop the run.

## Per-item evidence

| Artifact | Contents |
|---|---|
| `tasks.json` | Every original scoring slot, benchmark, local gold metadata, full messages, model, output cap, temperature and request hash |
| `responses.jsonl` | Append-only attempts: status, extracted raw response, parsed prediction, timestamp, gateway task ID, HTTP status and available request ID |
| `*_details.jsonl` | One row per scoring slot, preserving duplicate inputs; status, task/cache IDs, raw reply and parsed decision |
| `*_summary.json` | Metrics, scored/total/excluded tasks and failure counts |
| `source_manifest.json`, `input_manifest.json`, `ugc_gt_sources.json` | Source and input hashes |
| external configuration and imported response journals | Exact settings, output-limit overrides and earlier successful replies reused by this run |

VC details include question, dimension, gold answer, prediction, correctness and answerability. OC details hold every blank prediction; its original input retains the gold and modality. UGC details include dimension, category and numeric score; the task messages retain question/reference text. Preserve all imported journals in the original priority order so a complete reply history can be replayed.

## Offline replay: no new API calls

```bash
python -m soda.eval.replay_caption_scores \
  --tasks /path/to/judge-results/tasks.json \
  --inputs /path/to/inference/merged \
  --responses /path/to/imported/responses.jsonl \
  --responses /path/to/judge-results/responses.jsonl \
  --output /path/to/new-empty-replay-directory
```

Omit the imported journal option when none was used. Supply journals in their original `cache_files` order, followed by the run's own journal. Replay validates request content hashes and checks each saved successful prediction against the current parser. It streams journals and reuses the original aggregation function. Outputs include the three benchmark detail/summary files, **`omni_cloze_blanks.jsonl`** with each blank's correct/unknown/wrong outcome and numerator/denominator contributions, and a hash manifest. Preserve original inference inputs: their gold labels and modality assignments determine aggregation. Replay records their hashes for comparison with the original manifest. An existing nonempty output directory is rejected.

Use explicit metric names in result tables: OC `accuracy` or `score`, VC AR/IR/CR, UGC category/overall scores, VideoHallucer core/all, and Video-MME raw/group/per-level scores. Fractions in OC/VC/VideoHallucer/Video-MME summaries are multiplied by 100 for percentage tables; UGC summaries are already on a 0–100 scale.
