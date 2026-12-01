# Saved evaluation records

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
