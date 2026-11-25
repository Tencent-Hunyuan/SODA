# Running training

## Single node

    bash scripts/train.sh --model /path/to/model --jsonl /path/to/train.jsonl --output outputs/soda

The default uses eight GPUs. --nproc changes the number of GPUs and therefore the effective Phase B batch. --rounds defaults to2. --backend defaults to vllm_dp. --teacher defaults to frozen. Independent multi-pass QA is built in, with explicit request seeds. All Phase A output caps are4096.

## Multiple nodes with shared storage

Phase A splits across nodes. Phase B and merge run on node0 only. All nodes need the same repository, model, data, Python environment and writable output path.

Start the following command once on each allocated node, substituting node_rank=0,...,num_nodes-1:

    bash scripts/train.sh --model /shared/model --jsonl /shared/train.jsonl --output /shared/soda-output --num-nodes 8 --node-rank node_rank --run-id run_001

The run ID must be identical across nodes and unique for a fresh run. Use your cluster scheduler or SSH to start one process per node; allocate idle resources before starting. No machine addresses or cluster-specific job commands are bundled.

The equivalent environment variables are SODA_NUM_NODES, SODA_NODE_RANK and SODA_RUN_ID. Logs are written per node under the output directory.

## Outputs and resume

Each round contains train_data.jsonl, its .audit.jsonl sidecar, a LoRA checkpoint and merged/. The audit records draft, questions, raw votes, accepted QA, revision, quality filters and drop reasons.

If train_data.jsonl already exists and is nonempty, Phase A is skipped. A synchronization directory is created even in this cached-data branch. Existing checkpoints and merged models are reused by the script. Inspect the output before reusing a run ID; choose a fresh output directory for a different recipe.

Do not run multiple launchers against the same output/run ID. Retain logs for failed runs; check all node processes before attempting a resume.

## Phase A CLI

The training script supplies the complete recipe. Direct generation is also supported:

    python -m soda.prepare_swift_data --model /path/to/model --jsonl data/train.jsonl --output outputs/phase_a.jsonl --backend vllm_dp --num-gpus 8

Its QA/QGen defaults match the selected independent-vote recipe. Full option help:

    python -m soda.prepare_swift_data --help
