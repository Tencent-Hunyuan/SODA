# Data

## Training videos

`train.jsonl` lists the 2,000 videos used in the paper, stratified by YouTube category (5–180 s, median 89 s). Each row points to `data/videos/<md5>.mp4` (paths are relative to the repository root, which `scripts/train.sh` uses as its working directory) and keeps the source metadata in `meta` (`video_id`, `page_url`, `title`, `author`, `duration`, `yt_category`, ...). Video files are not included in this repository; download them from `page_url` into `data/videos/` with the file names given in `video`.

SODA trains on unlabeled videos only. `scripts/train.sh` reads a JSONL (default `data/train.jsonl`) with one video per line:

```json
{"video": "/abs/path/to/video_0001.mp4", "question": "Describe this video."}
{"video": "https://example.com/video_0002.mp4", "question": "Describe this video."}
```

| Field | Required | Notes |
|---|---|---|
| `video` | yes | Local path or `http(s)` URL. URLs are downloaded in parallel to `<jsonl_dir>/videos/` (override with `--video-cache-dir` in `soda.prepare_swift_data`). Rows whose video is missing are skipped. |
| `question` | yes | Rows without it are skipped. Its content is not used by Phase A; `"Describe this video."` is fine. |
| `meta` | no | Any extra fields are carried through untouched. |

Videos should contain an audio track; Qwen2.5-Omni interleaves audio and video tokens, so samples whose audio cannot be decoded are dropped in Phase A. See `train_example.jsonl` for the format.

## Phase A output (`outputs/soda/round_<k>/train_data.jsonl`)

Each line is one ms-swift OPSD sample:

```json
{
  "messages": [
    {"role": "user", "content": "<caption prompt>"},
    {"role": "assistant", "content": "<revised caption>"}
  ],
  "teacher_prompt": "<revision prompt: draft caption + Revision QA Bank>",
  "videos": ["/abs/path/to/video_0001.mp4"]
}
```

The sidecar `train_data.jsonl.audit.jsonl` stores, for every video (including dropped ones), the draft caption, audit questions, raw and voted answers, the revised caption, and the drop reason if any.

## Evaluation benchmarks

`scripts/eval.sh` expects the following layout under `data/benchmarks/` (override with `--bench-root`). Obtain each benchmark from its official release.

```
data/benchmarks/
├── Omni-Cloze/
│   ├── omni_cloze.jsonl
│   └── videos/*.mp4
├── vcapsbench/
│   └── videos/*.mp4                      # VCapsBench videos (reused by VCapsBench-Omni)
├── vcapsbench-omni/
│   └── data/VCapsBench_Omni.jsonl
├── UGC-VideoCap/
│   ├── final_caption_qa.json
│   ├── back_ground_change_new.json, object.json, tone.json, voice_source.json, ocr.jsonl
│   └── videos/UGC_VideoCap/video/*.mp4   # or videos/*.mp4
├── VideoMMEv2/
│   ├── test.parquet
│   └── videos/*.mp4                      # or videos_extracted/*.mp4
└── hallucination/VideoHallucer/
    └── <subset>/<subset>.json + <subset>/videos/*.mp4
        # subsets: object_relation, temporal, semantic_detail,
        #          external_factual, external_nonfactual, interaction, fact_detect
```

Run `python -m soda.eval.prepare_eval_inputs --list` to check which benchmarks are found.
