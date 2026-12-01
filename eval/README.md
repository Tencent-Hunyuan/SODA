# Evaluation

## Public benchmark evaluation

Run the commands below from the repository root. You can evaluate any one benchmark independently.

| Benchmark | ID for `--only` | Scoring |
| --- | --- | --- |
| Omni-Cloze | `omni_cloze` | A text judge fills the blanks using the generated caption. |
| UGC-VideoCap | `ugc_videocap` | A text judge rates how well the caption covers the annotated details. |
| VideoHallucer | `videohallucer` | The local scorer checks paired yes/no answers. |
| Video-MME v2 | `videomme_v2` | The local scorer compares each answer with the correct option. |

### 1. Check paths and prepare the run

Set `MODEL` to your merged checkpoint. Set `BENCH_ROOT` to the directory above the benchmark folders shown in the [data layout](../data/README.md#evaluation-benchmarks). Use a separate output root for each model run, especially if multiple checkpoints share the name `merged`.

```bash
MODEL=/shared/soda/run_001/round_2/merged
BENCH_ROOT=data/benchmarks
OUTPUT_ROOT=outputs/eval/run_001
RESULTS="$OUTPUT_ROOT/$(basename "$MODEL")"

python -m soda.eval.prepare_eval_inputs --root "$BENCH_ROOT" --list
```

`found` means the benchmark directory exists. During input preparation, the script prints the number of records it built for each selected benchmark. Check these counts before interpreting the scores.

### 2. Generate predictions

This example runs all four public benchmarks on one GPU. To run a subset, change `BENCHMARKS` to one ID or a comma-separated list. Set `--num-gpus` to the number of GPUs you want to use.

```bash
BENCHMARKS=omni_cloze,ugc_videocap,videohallucer,videomme_v2
bash scripts/eval.sh --model "$MODEL" --bench-root "$BENCH_ROOT" \
  --output "$OUTPUT_ROOT" --only "$BENCHMARKS" --num-gpus 1 --skip-score
```

For each selected benchmark, `<id>_input.jsonl` contains the prepared prompts and `<id>_output.jsonl` contains the model predictions. Both are in `$RESULTS`. If you already have predictions, set `RESULTS` to their directory and start below.

### 3. Score the predictions

Run the command for each benchmark you evaluated. VideoHallucer and Video-MME v2 use the gold answers stored alongside the predictions.

```bash
python -m soda.eval.score_videohallucer \
  --input "$RESULTS/videohallucer_output.jsonl" \
  --output "$RESULTS/videohallucer_scores.json"

python -m soda.eval.score_videomme_v2 \
  --input "$RESULTS/videomme_v2_output.jsonl" \
  --output "$RESULTS/videomme_v2_scores.json"
```

For Omni-Cloze and UGC-VideoCap, configure an OpenAI-compatible Chat Completions endpoint and set `JUDGE_API_KEY` in your environment. The example uses Gemini 2.5 Pro. UGC-VideoCap also reads its question annotations from `--data-dir`.

```bash
export JUDGE_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
JUDGE_MODEL=gemini-2.5-pro

python -m soda.eval.score_omni_cloze \
  --input "$RESULTS/omni_cloze_output.jsonl" \
  --output "$RESULTS/omni_cloze_scores.json" \
  --judge "$JUDGE_MODEL"

python -m soda.eval.score_ugc_videocap \
  --input "$RESULTS/ugc_videocap_output.jsonl" \
  --data-dir "$BENCH_ROOT/UGC-VideoCap" \
  --output "$RESULTS/ugc_videocap_scores.json" \
  --judge "$JUDGE_MODEL"
```

Each command writes a `*_scores.json` file. Read the following fields when comparing with the paper.

- **Omni-Cloze** uses `score` (correct minus wrong, divided by total blanks). Check the log's `Total scored` count. To score a different set of captions or use a different judge, pass a fresh file path with `--predictions-cache`.
- **UGC-VideoCap** reports `category_scores` and their mean in `overall`. Check that the visual, audio and detail categories all appear, along with the number of scored items in `n_scored`.
- **VideoHallucer** reports the five core subsets in `overall_core`. A pair counts as correct when the model answers both questions correctly.
- **Video-MME v2** reports accuracy by difficulty in `by_level`. The paper's ablation table lists L1, L2 and L3 separately.

## Saved evaluation records

The [records](records/) contain per-sample results for the paper's Frozen Teacher + Dual Stream model after Round 2. Each JSONL line contains one sample.

- [Omni-Cloze](records/omni_cloze_cases.jsonl) has 2,320 captions with cloze questions, options, gold answers, and the parsed judge responses in `cloze_prediction`.
- [VideoHallucer](records/videohallucer_cases.jsonl) has 2,300 questions with gold answers, model answers, and question pair and subset labels.
- [Video-MME v2](records/videomme_v2_cases.jsonl) has 3,200 questions with options, gold answers, model answers, and level and group labels.

Run from the repository root to recompute the scores without calling a judge API.

```bash
python eval/recompute_paper_records.py
```

Add `--output report.json` to save the JSON report to a new file.

## Paper columns

| Field | Recomputed (%) | Paper |
|---|---|---|
| Omni-Cloze `score`, visual / audio / audio-visual / total | 27.08 / 21.91 / 24.83 / 25.02 | 27.1 / 21.9 / 24.8 / 25.0 |
| VideoHallucer `overall_core`, basic / hallucinated / overall | 75.92 / 62.40 / 51.54 | 75.9 / 62.4 / 51.5 |
| Video-MME v2 `by_level`, L1 / L2 / L3 | 32.07 / 18.71 / 19.83 | Ablation table 32.1 / 18.7 / 19.8. |

Omni-Cloze has 69,600 blanks. The report keeps both `accuracy` and `score`. The paper reports `score`, which is `(correct - wrong) / total`. The VideoHallucer main result uses the 5 core subsets, 976 pairs.
