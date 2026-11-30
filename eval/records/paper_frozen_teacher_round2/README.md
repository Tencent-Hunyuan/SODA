# Evaluation Records

Saved evaluation of the Frozen Teacher, Dual Stream, Round 2 run. The files keep the model answers and the judge replies stored with that run. No later API call was used to fill in missing replies.

## Files

| File | Rows | Contents |
|---|---:|---|
| `omni_cloze_cases.jsonl` | 2320 | Model caption, original cloze passage, options, gold answers, and the parsed per-blank judge JSON `cloze_prediction` |
| `videohallucer_cases.jsonl` | 2300 | Question, gold answer, raw model answer, pair id, and subset |
| `videomme_v2_cases.jsonl` | 3200 | Question, options, gold answer, raw model answer, level, and group |
| `original_summaries.json` | 4 benchmarks | Original score summaries, with values and judge markers kept as stored |
| `manifest.json` | — | Source filenames, SHA256 hashes, exported row counts, and field notes |

Each JSONL row is one evaluation sample. Omni-Cloze stores the parsed judge JSON. The original raw HTTP reply was not saved. VCapsBench-Omni is present only as the historical aggregate in `original_summaries.json` (Gemini 2.5 Pro, audio-only input).

## Recompute

From the repository root:

```bash
python eval/recompute_paper_records.py --output /path/to/new-report.json
```

The script rescores with the functions in this repository and does not call an API. Omni-Cloze is recounted from the saved per-blank choices. VideoHallucer and Video-MME v2 are rescored from the saved model answers. Omit `--output` to print only whether the recomputed metrics match `original_summaries.json`.

## Paper columns

| Field | Recomputed (%) | Paper |
|---|---|---|
| Omni-Cloze `score`, visual / audio / audio-visual / total | 27.08 / 21.91 / 24.83 / 25.02 | 27.1 / 21.9 / 24.8 / 25.0 |
| VideoHallucer `overall_core`, basic / hallucinated / overall | 75.92 / 62.40 / 51.54 | 75.9 / 62.4 / 51.5 |
| Video-MME v2 `by_level`, L1 / L2 / L3 | 32.07 / 18.71 / 19.35 | Ablation table 32.1 / 18.7 / 19.4. Main table L3 is 19.8 |

Omni-Cloze has 69,600 blanks. The report keeps both `accuracy` and `score`. The paper reports `score`, which is `(correct - wrong) / total`. The VideoHallucer main result uses the 5 core subsets, 976 pairs.
