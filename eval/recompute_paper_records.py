"""Recompute the saved paper-run records locally, without judge API calls."""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from soda.eval import score_omni_cloze as oc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, help="Directory of saved records")
    parser.add_argument("--output", type=Path, help="Optional new JSON report file")
    args = parser.parse_args()
    private_records = args.records is not None
    if args.records is None:
        args.records = ROOT / "eval/records/paper_frozen_teacher_round2"
    if args.output and args.output.exists():
        raise ValueError("Output exists; choose a new report file")
    def rows(name):
        return [json.loads(s) for s in (args.records / (name + "_cases.jsonl")).read_text().splitlines() if s.strip()]
    originals = json.loads((args.records / "original_summaries.json").read_text())
    results = {"omni_cloze": oc.compute_scores(rows("omni_cloze"))}
    vc_records = args.records / "vcapsbench_omni_cases.jsonl"
    if private_records and vc_records.is_file():
        from soda.eval import score_vcapsbench_omni as vc

        qa = rows("vcapsbench_omni")
        for r in qa:
            if r["status"] == "scored":
                pred = vc._parse_judge_response(r["raw_response"])
                if pred != r["pred_answer"]:
                    raise ValueError("Saved VC answer disagrees with parser at case " + str(r["case_index"]))
                r["answerable"] = pred in ("yes", "no")
                r["correct"] = int(pred == r["gt_answer"])
        results["vcapsbench_omni"] = {
            "overall": vc._compute_metrics(qa),
            "per_modality": {m:vc._compute_metrics([r for r in qa if r["modality"]==m]) for m in sorted({r["modality"] for r in qa})},
            "per_dimension": {d:vc._compute_metrics([r for r in qa if r["dimension"]==d]) for d in sorted({r["dimension"] for r in qa})}}
    with tempfile.TemporaryDirectory() as tmp:
        for name in ["videohallucer", "videomme_v2"]:
            out = Path(tmp) / (name + ".json")
            subprocess.run([sys.executable,"-m","soda.eval.score_"+name,"--input",str((args.records/(name+"_cases.jsonl")).resolve()),"--output",str(out)],cwd=ROOT,check=True,capture_output=True,text=True)
            results[name] = json.loads(out.read_text())
    checks = {b:all(originals[b].get(k)==v for k,v in result.items()) for b,result in results.items()}
    report = {"original_summary_matches":checks,"recomputed":results,
              "paper_table_mapping":{"omni_cloze":"score and modality_scores.*.score","vcapsbench_omni":"overall AR/IR/CR","videohallucer":"overall_core","videomme_v2":"by_level; L3 matches ablation 19.4, main table has 19.8"}}
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"original_summary_matches": checks}, indent=2))
    if not all(checks.values()):
        raise SystemExit("Recomputed metrics differ from stored summaries")


if __name__ == "__main__":
    main()
