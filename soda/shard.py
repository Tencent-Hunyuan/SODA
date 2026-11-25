"""Split / merge helpers for multi-node Phase A.

    python -m soda.shard split INPUT.jsonl --num-shards 8 --output-dir DIR \
        [--limit N | --random-limit N] [--seed 42]
    python -m soda.shard merge --inputs node_0/train_data.jsonl node_1/... \
        --output round_1/train_data.jsonl

``split`` writes ``DIR/shard_<i>.jsonl`` (round-robin). ``--limit`` /
``--random-limit`` select rows exactly like ``soda.prepare_swift_data`` does
for a single node. ``merge`` concatenates the per-node Phase A outputs,
de-duplicating by video, and merges the ``.audit.jsonl`` sidecars too.
"""
from __future__ import annotations

import argparse
import json
import os
import random


def _split(args: argparse.Namespace) -> None:
    with open(args.input, encoding="utf-8") as f:
        rows = [line for line in f if line.strip()]
    if args.random_limit is not None and args.random_limit < len(rows):
        rows = random.Random(args.seed).sample(rows, args.random_limit)
    elif args.limit is not None:
        rows = rows[: args.limit]

    os.makedirs(args.output_dir, exist_ok=True)
    shards = [[] for _ in range(args.num_shards)]
    for i, line in enumerate(rows):
        shards[i % args.num_shards].append(line)
    for i, lines in enumerate(shards):
        path = os.path.join(args.output_dir, f"shard_{i}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(lines)
        print(f"  shard {i}: {len(lines)} rows -> {path}")
    print(f"  total: {len(rows)} rows in {args.num_shards} shards")


def _merge_files(inputs: list[str], output: str, key) -> int:
    seen = set()
    n = 0
    with open(output, "w", encoding="utf-8") as out:
        for path in inputs:
            if not os.path.isfile(path):
                print(f"  WARNING: missing {path}")
                continue
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    k = key(json.loads(line))
                    if k is not None and k in seen:
                        continue
                    seen.add(k)
                    out.write(line if line.endswith("\n") else line + "\n")
                    n += 1
    return n


def _merge(args: argparse.Namespace) -> None:
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    n = _merge_files(args.inputs, args.output,
                     key=lambda r: (r.get("videos") or [None])[0])
    print(f"  merged {n} training rows -> {args.output}")
    audits = [p + ".audit.jsonl" for p in args.inputs]
    if any(os.path.isfile(p) for p in audits):
        m = _merge_files(audits, args.output + ".audit.jsonl", key=lambda r: r.get("video"))
        print(f"  merged {m} audit rows -> {args.output}.audit.jsonl")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("split")
    s.add_argument("input")
    s.add_argument("--num-shards", type=int, required=True)
    s.add_argument("--output-dir", required=True)
    s.add_argument("--limit", type=int, default=None)
    s.add_argument("--random-limit", type=int, default=None)
    s.add_argument("--seed", type=int, default=42)
    s.set_defaults(fn=_split)

    m = sub.add_parser("merge")
    m.add_argument("--inputs", nargs="+", required=True)
    m.add_argument("--output", required=True)
    m.set_defaults(fn=_merge)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
