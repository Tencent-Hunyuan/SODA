# 正文旧模型的逐条评测记录

这批记录来自 Frozen Teacher + Dual Stream + Round 2 的历史评测。文件保留实际模型回答与已保存的 judge 返回；未调用 API 补造历史记录。

| 文件 | 条数 | 保存内容 |
|---|---:|---|
| `omni_cloze_cases.jsonl` | 2320 | 模型 caption、原 cloze/选项/标准答案、judge 返回的逐空 JSON `cloze_prediction` |
| `vcapsbench_omni_cases.jsonl` | 36718 | 模型 caption、问题、标准答案、judge 原文 `raw_response`、解析答案、状态；包含366条失败 |
| `videohallucer_cases.jsonl` | 2300 | 问题、标准答案、模型原始回答、配对与子集信息 |
| `videomme_v2_cases.jsonl` | 3200 | 问题/选项、标准答案、模型原始回答、level和分组关系 |
| `ugc_videocap_cases.jsonl` | 999 | 模型 caption；旧脚本没有保存逐条 judge 回复与分数 |
| `original_summaries.json` | 5个benchmark | 原评分汇总，原样保留数值与judge标记 |
| `manifest.json` | — | 来源文件名、SHA256、导出记录数和字段说明 |

JSONL每行是一个JSON对象。删除了本机视频路径；VC失败回复中的服务地址做了遮盖，`transport_text_redacted` 标明这些记录。成功judge回复原文保留。OC当时保存的是解析后的judge JSON，原HTTP回复没有落盘。

在仓库根目录执行，无需API：

```bash
python eval/recompute_paper_records.py --output /path/to/new-report.json
```

复算使用仓库现有评分函数：OC从逐空选项重新计数，VC从judge原文重新解析并对照标准答案，VideoHallucer和Video-MME从模型回答重新评分。

| 对应字段 | 复算结果（百分数） | 正文对应 |
|---|---|---|
| OC `score`，Vis/Aud/AV/Total | 27.08 / 21.91 / 24.83 / 25.02 | 27.1 / 21.9 / 24.8 / 25.0 |
| VC `overall` AR/IR/CR | 47.68 / 30.27 / 68.38 | 47.7 / 30.3 / 68.4 |
| VideoHallucer `overall_core` Basic/Hallu/Overall | 75.92 / 62.40 / 51.54 | 75.9 / 62.4 / 51.5 |
| Video-MME `by_level` L1/L2/L3 | 32.07 / 18.71 / 19.35 | 消融表32.1 / 18.7 / 19.4；主表L3写19.8 |

VC使用旧 `audio_only` 输入版本，成功36352题、失败366题，judge标记Gemini 2.5 Pro。OC共有69600空，`accuracy`与`score`均在复算报告中保留，正文对应`score`。VideoHallucer主结果采用core 5子集、976对问题。

UGC旧汇总标记GPT-4o、556项评分，Aud/Vis/Det/Avg为73.1/44.2/73.3/63.53；正文为73.1/57.2/73.3/67.8。当前保存的文件中缺少逐条judge分数及正文视觉/平均分对应记录，复算报告对此标记`missing_per_item_judge_scores`。
