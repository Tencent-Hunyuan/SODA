# Default vLLM independent-vote recipe

Phase A uses `vllm_dp`: one vLLM engine with tensor parallel size1 per GPU. The recipe retains the original prompts, dual-stream structure, line parser, successful-answer denominator and revision rules.

## Phase A

| Setting | Value |
|---|---|
| Draft output cap | 4096 tokens |
| Caption-grounded QGen output cap | 4096 tokens |
| Video-grounded QGen output cap | 4096 tokens |
| Teacher QA output cap, per pass | 4096 tokens |
| Teacher revision output cap | 4096 tokens |
| vLLM context limit | 32768 tokens, including input and output |
| Student / teacher pixels | 151200 / 302400 |
| Video fps / frame cap, both views | 1 / 100 |
| Audio | Full track, 16000 Hz; audio_max_seconds=0 |
| Initial questions | 28 |
| QA passes / temperature / top_p / top_k | 5 / 0.7 / 0.95 / 20 |
| QA acceptance | 0.6 of successfully parsed answers |
| Video-QGen pivot threshold / maximum dimensions | 0.6 / 8 |
| Draft sampling | temperature0.7, top_p0.95, top_k20; minimum80 tokens |
| QGen / revision decoding | Greedy |
| vLLM maximum sequences / memory fraction | 16 / 0.8 |

The shell entry point, direct Phase A CLI and config share these defaults. Each stage passes its output cap directly to vLLM `SamplingParams.max_tokens`. The debug recipe also keeps the 4096-token caps.

Each QA pass uses seed `1729 + pass * 1000003 + task_index`. The seed is passed explicitly to vLLM per request, with one completion per request. Missing outputs retain their sampling slots. Single-pass QA is greedy. The task index is within the valid task list on each node.

Teacher pixels and fps are forwarded to decoding for QA, video-grounded QGen and revision. Revision inherits the QA teacher view unless explicitly overridden. Both views retain the same frame cap and audio. Video-grounded QGen receives its original system prompt as well as its user prompt.

Single-line multiple-Q answers retain the original parser behavior. Missing parsed answers reduce the denominator; one matching parsed answer out of one valid answer has agreement1.0.

## Phase B

| Setting | Value |
|---|---|
| Rounds | 2 |
| Teacher | Frozen base model |
| LoRA | rank64, alpha128, q/k/v/o projections |
| Batch | 8 GPUs × per-device2 × accumulation1 =16 |
| Learning rate | 5e-5 |
| Loss | generalized JSD, beta0.7, temperature1 |
| Trajectory | Fixed revised-caption targets; lmbda0 |
| Teacher context | Original draft + accepted QA + revision instructions |
| max_length / completion | 32768 / 4096 |
| Visual budget, student and teacher | 151200pixels, 1fps, at most100frames |

Round2 Phase A uses the merged round1 model. Phase B trains the original base with the preceding round's adapter. The vision encoder/alignment modules remain frozen. Training uses the bundled ms-swift.

## Source and runs

The repository contains source, public manifests and generic documentation. Checkpoints, machine-specific launch files, experiment logs and judge credentials are stored separately. Use a fresh output directory when changing the generation recipe; cached Phase A data is reused on resume.

For interleaved audio/video, the video placeholder carries both modalities. The backend forwards the actual sampled fps and disables partial modality preprocessing caching so paired audio and video are processed together across pixel budgets. Generation failures stop Phase A and retain worker logs.
