"""Recompute caption metrics from recorded judge replies; no API calls."""
import argparse
import hashlib
import json
from pathlib import Path
from . import score_captions as scoring


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def replay(tasks_path, input_dir, response_paths, output_dir):
    tasks_path, input_dir, output_dir = map(Path, (tasks_path, input_dir, output_dir))
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Use an empty output directory to preserve existing results")
    tasks = json.loads(tasks_path.read_text())
    if not tasks:
        raise ValueError("No scoring tasks")
    models = {t["body"]["model"] for t in tasks}
    if len(models) != 1:
        raise ValueError("Replay one judge model at a time")
    unique = {t["key"]: t for t in tasks}
    for t in tasks:
        actual = hashlib.sha256(json.dumps(
            {"route": t["route"], "body": t["body"]},
            sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        if actual != t["key"]:
            raise ValueError("Recorded task content hash mismatch: " + t["task_id"])
    cache = {}
    sources = []
    for filename in response_paths:
        path = Path(filename)
        sources.append({"name": path.name, "sha256": sha256(path)})
        with path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                item = json.loads(line)
                key = item["key"]
                if key not in unique or cache.get(key, {}).get("status") in scoring.TERMINAL:
                    continue
                cache[key] = item
    for key, item in cache.items():
        if item["status"] == "scored":
            parsed = scoring.parse(unique[key], item.get("raw_response", ""))
            if parsed is None or parsed != item.get("prediction"):
                raise ValueError("Recorded prediction differs from parser: " + key)
    inputs = {}
    input_hashes = {}
    for benchmark in sorted({t["benchmark"] for t in tasks}):
        path = input_dir / (benchmark + "_output.jsonl")
        inputs[benchmark] = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
        input_hashes[path.name] = sha256(path)
    output_dir.mkdir(parents=True, exist_ok=True)
    previous = scoring.D, scoring.MODEL
    try:
        scoring.D, scoring.MODEL = output_dir, next(iter(models))
        scoring.aggregate(tasks, inputs, cache)
        # Expand the video-level OC replies into individual blank decisions.
        with (output_dir / "omni_cloze_blanks.jsonl").open("w") as f:
            for t in tasks:
                if t["benchmark"] != "omni_cloze":
                    continue
                c = cache.get(t["key"], {"status": "pending"})
                item = inputs["omni_cloze"][t["meta"]["input_index"]]
                for i, blank in enumerate(item["meta"]["cloze"]["blanks"], 1):
                    raw = (c.get("prediction") or {}).get(str(i)) if c["status"] == "scored" else None
                    pred = raw.split(":")[0].strip() if raw else None
                    gold = blank.get("answer_key")
                    outcome = ("excluded" if not pred or not gold else
                               "correct" if pred == gold else "unknown" if pred == "E" else "wrong")
                    row = dict(task_id=t["task_id"], input_index=t["meta"]["input_index"],
                               video_id=t["meta"]["video_id"], blank_index=i,
                               modality=blank.get("required_modality", "unknown"),
                               gold=gold, prediction=pred, status=c["status"], outcome=outcome,
                               accuracy_numerator=int(outcome == "correct"),
                               score_numerator=int(outcome == "correct") - int(outcome == "wrong"),
                               denominator=int(outcome != "excluded"))
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        scoring.atomic("replay_manifest.json", dict(
            judge=scoring.MODEL, tasks_sha256=sha256(tasks_path), inputs=input_hashes,
            response_sources=sources, task_slots=len(tasks), unique_requests=len(unique),
            scored_unique=sum(c["status"] == "scored" for c in cache.values()),
            parser_verified=True, network_requests=0,
            source_sha256={q.name:sha256(q) for q in [Path(__file__), Path(scoring.__file__),
                Path(scoring.vc.__file__),Path(scoring.oc.__file__),Path(scoring.ugc.__file__)]}))
    finally:
        scoring.D, scoring.MODEL = previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True, help="Recorded tasks.json")
    parser.add_argument("--inputs", required=True, help="Original inference output directory")
    parser.add_argument("--responses", action="append", required=True,
                        help="Response journals in original cache priority order; repeat option")
    parser.add_argument("--output", required=True, help="New empty directory")
    args = parser.parse_args()
    replay(args.tasks, args.inputs, args.responses, args.output)


if __name__ == "__main__":
    main()
