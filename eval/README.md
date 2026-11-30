# Evaluation records

Saved outputs from the paper run, plus a script that rescores them with the scoring functions already in this repository. Rescoring does not call a judge API.

## Records

The [Frozen Teacher, Round 2](records/paper_frozen_teacher_round2/README.md) set keeps the model answers, saved judge replies, gold answers, failure states, and the original score summaries.

That index also lists which paper columns each field maps to, which benchmarks have no per-sample file, and the denominators used for each score.

## Recompute

From the repository root:

```bash
python eval/recompute_paper_records.py
```

The script prints whether the recomputed metrics match the stored summaries. To write the full report to a new file:

```bash
python eval/recompute_paper_records.py --output /path/to/new-report.json
```
