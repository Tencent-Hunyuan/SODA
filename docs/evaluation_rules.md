# Evaluation rules and per-item accounting

This document specifies the repository scoring implementation. Full judge prompts are in [evaluation_prompts.md](evaluation_prompts.md), copied verbatim from the source constants. The [runner guide](evaluation.md) describes API execution, saved evidence and offline replay. Caption judges receive text; VideoHallucer and Video-MME v2 score the evaluated model's own answers without an API judge.

## Omni-Cloze

Source: [`score_omni_cloze.py`](../soda/eval/score_omni_cloze.py), `check_format` and `compute_scores`.

Each request contains a generated caption and one video's cloze passage/options. Before sending, remove `answer`, `distractors`, `answer_index`, `answer_key` and `required_modality` from every blank. The gold answers remain local. The judge selects A–D using the caption or E for information not given; it returns a JSON object with exactly keys `1` through the number of blanks, each value `LETTER: text`. The batch parser accepts JSON fences or extracts the outer JSON object, then applies `check_format`.

For every valid blank, compare the letter with `answer_key` **before** checking E:

| Decision | Correct count | Unknown count | Wrong count | Denominator |
|---|---:|---:|---:|---:|
| Prediction equals gold | 1 | 0 | 0 | 1 |
| Prediction is E and differs from gold | 0 | 1 | 0 | 1 |
| Other valid prediction differs from gold | 0 | 0 | 1 | 1 |
| Missing prediction or gold | 0 | 0 | 0 | 0 |

Let C, U, W be these counts and N=C+U+W.

- `accuracy = C / N`
- `score = (C - W) / N`
- `modality_scores[modality]` applies the same formulas using each blank's `required_modality`.
- Overall is pooled over blanks, rather than a mean over videos or modality means.

Example: 2 correct, 1 wrong and 1 E gives accuracy **50%** and score **25%**. A failed API response excludes that request's blanks and is retained in `failure_counts`. Original input rows remain separate scoring slots even when their identical requests share one cached reply.

**Historical paper mapping:** the SODA row 27.1 / 21.9 / 24.8 / 25.0 uses `modality_scores.*.score` and top-level `score`. Use those fields when reproducing that row. Report `accuracy` and `score` with their explicit names.

## VCapsBench-Omni

Source: [`score_vcapsbench_omni.py`](../soda/eval/score_vcapsbench_omni.py), `_parse_qa_string`, `_parse_judge_response`, `_compute_metrics`.

Each QA string is `dimension*question*answer`. The judge sees the caption and question; the gold answer is used locally. It returns `Yes`, `No` or `Unanswerable`, followed by `@@@` and an explanation. The parser examines the prefix before `@@@`, lowercases it, normalizes yes/no punctuation, accepts prefixes beginning yes/no, and recognizes `unanswerable`. Other outputs are parse failures. The raw reply is retained.

For a successfully parsed question:

| Prediction | Answerable | Correct | Incorrect | Scored |
|---|---:|---:|---:|---:|
| Yes/No matching gold | 1 | 1 | 0 | 1 |
| Yes/No differing from gold | 1 | 0 | 1 | 1 |
| Unanswerable | 0 | 0 | 0 | 1 |
| API/parse failure | 0 | 0 | 0 | 0 |

For N scored questions, C correct, I incorrect and U unanswerable:

- `AR = C / N`
- `IR = I / (C + I)`; zero when there are no answerable predictions.
- `CR = (C + I) / N`
- Rates are rounded to four decimal places; `n_failed` retains excluded slots.

Example: one correct, one incorrect, one unanswerable and one API failure gives N=3, failed=1, AR=33.33%, IR=50%, CR=66.67%.

Dimensions prefixed `audio.` map to audio; `avjoint.` to audio-visual joint; all remaining dimensions to visual. Overall, modality and dimension metrics use their own pooled counts. Benchmark input variants must be named and hashed: historical `audio_only` filenames identify a separate saved input variant.

## UGC-VideoCap

Source: [`score_ugc_videocap.py`](../soda/eval/score_ugc_videocap.py), prompt constants, `_parse_score`, `DIMENSION_CATEGORY`; batch aggregation in [`score_captions.py`](../soda/eval/score_captions.py).

A task consists of caption plus ground-truth question/answer, options when present, or OCR strings. OCR uses the OCR prompt; tasks with options use the multiple-choice prompt; others use the open-answer prompt.

| Score | Open-answer rubric | Multiple-choice rubric | OCR rubric |
|---|---|---|---|
| 10 | Captures all answer details | Clearly supports correct answer | All or nearly all text accurately mentioned |
| 7–9 | Most key information; minor omissions | Mostly supports answer; some ambiguity | Most key text mentioned |
| 4–6 | Partial coverage | Partial support | Some text mentioned |
| 1–3 | Little or no coverage | No support or contradiction | Little or no text mentioned |

The parser scans whitespace-separated tokens and takes the first integer in [1,10]. Thus `8` and `Score: 8` parse; `8/10` and `8.0` alone fail. Successful scores count once per task.

| Category | Included dimensions |
|---|---|
| visual | `back_ground_change_new`, `object` |
| audio | `tone`, `voice_source` |
| details | `final_caption_qa`, `ocr` |

For each category, pool its successful task scores, average, round to two decimals, multiply by 10 and round to two decimals. Repeat per dimension for dimension summaries. Overall is the arithmetic mean of the **present category scores**, rounded to two decimals. Tasks weight their category mean equally; categories weight overall equally. Example: visual tasks [10,2] yield 60, audio [8] yields 80, details [5] yields 50, overall 63.33. Record task counts and missing categories alongside scores; `n_videos` counts input captions, not successful judge tasks.

## VideoHallucer

Source: [`score_videohallucer.py`](../soda/eval/score_videohallucer.py).

Parse an initial yes/no (with optional `answer:`), otherwise take the first matching affirmative/negative term. Source regexes define synonyms such as true/false. Unparseable answers count as wrong and increment `n_unparseable`.

Pair by `(subset, pair_id)` and role (`basic`, `hallucination`). Basic and Hallucinated are correctness rates over their respective available roles. Overall is the fraction of **complete pairs with both correct**, using only complete pairs as its denominator. Two pairs with correctness (yes,yes) and (yes,no) give Basic=100%, Hallucinated=50%, Overall=50%. Duplicate same-pair/same-role records overwrite earlier records in the current scorer; validate unique roles before evaluation.

`overall_core` pools the five subsets `object_relation`, `temporal`, `semantic_detail`, `external_factual`, `external_nonfactual`. `overall_all` additionally includes other supplied subsets. Each rate is count-weighted, rounded to four decimals. The historical paper row uses `overall_core`.

## Video-MME v2

Source: [`score_videomme_v2.py`](../soda/eval/score_videomme_v2.py).

Parse the option letter on the first line, then fall back to the first standalone uppercase letter within the option range. Compare with the local gold letter. Unparseable answers count as wrong. `accuracy` is raw correct/questions. `by_level.L1/L2/L3.accuracy` uses raw correctness among questions explicitly assigned the corresponding integer level; questions without those levels remain in overall accuracy.

Groups use `(video_id, group_type, str(group_structure))`; question indices come from the numeric suffix of `question_id`. Validate four distinct questions per benchmark group. Relevance group score is correct/number of group records. Logic groups use ordered steps: `[1,[2,3],4]` becomes `{1}`, `{2,3}`, `{4}`. If any question in a step is wrong, **the entire failed step and every later step** receive zero. For answers [correct, correct, wrong, correct], raw accuracy=75%, but logic group score=25%. `strict_all4` is one only when the entire group is correct. `group_score` averages group scores; rates are rounded to four decimals.

The historical per-level table maps to `by_level`, while grouped and overall raw scores retain separate names.

## Coverage and comparisons

Publish input hashes, original slot counts, unique request counts, successful counts, exclusions by reason, and the exact metric field. API failures are excluded from caption-judge denominators and listed separately; deterministic QA parse failures count as wrong. For paired comparisons, join on the same input/question identifiers and report common coverage. Keep the full-run scores and common-subset scores separately named.
