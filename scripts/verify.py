"""Recompute every metric from the saved prediction stores and check the stored results.

Usage:  python scripts/verify.py [--results results] [--no-tables] [--no-bootstrap] [--only REGEX]

For each results/store/<tag>.npz: score it again (CPU only, same scoring seed) and
compare row by row with results/metrics/<tag>.json. Then rebuild the tables
(scripts/make_table.py), the summary tables (scripts/summary_report.py) and the paper assets (scripts/make_paper_assets.py) from those
metrics. Writes results/verify_report.json and exits non-zero on any mismatch.

Needs only results/ (stores carry targets and the normaliser sits in results/store/),
so it can be run on another machine without data/ or a GPU, except that the paper
forecast figure also reads data/processed/test.npz.
"""
import argparse
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

from icuwm.data.normalize import Normalizer
from icuwm.eval.predstore import load_store
from icuwm.eval.score import score_store
from icuwm.utils.io import atomic_write_json

ROOT = Path(__file__).resolve().parents[1]


def close(a, b, rtol=1e-9, atol=1e-12) -> bool:
    if a is None or b is None:
        return a is b
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= atol + rtol * abs(b)


def check(store_file: Path, res: Path, norm) -> dict:
    tag = store_file.stem
    mfile = res / "metrics" / f"{tag}.json"
    if not mfile.exists():
        return {"tag": tag, "status": "missing_metrics"}
    saved = json.load(open(mfile))
    st = load_store(store_file)
    df = score_store(st, norm, n_per_comp=saved["meta"]["n_per_comp"], seed=saved["meta"]["score_seed"])
    df["horizon"] = df["horizon"].astype(str)
    new = {(r.variable, r.horizon, r.metric): r.value for r in df.itertuples()}
    old = {(r["variable"], str(r["horizon"]), r["metric"]): r["value"] for r in saved["rows"]}
    bad = [{"key": list(k), "saved": old.get(k), "recomputed": new.get(k)}
           for k in sorted(set(new) | set(old), key=str) if not close(new.get(k), old.get(k))]
    return {"tag": tag, "status": "ok" if not bad else "mismatch", "n_rows": len(old),
            "n_mismatch": len(bad), "examples": bad[:5]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--only", default=None, help="regex on store tag")
    ap.add_argument("--no-tables", action="store_true")
    ap.add_argument("--no-bootstrap", action="store_true",
                    help="reuse results/analysis/paper_analysis.json instead of recomputing it")
    args = ap.parse_args()
    res = ROOT / args.results
    norm = Normalizer.from_dict(json.load(open(res / "store" / "norm_stats.json")))
    stores = sorted((res / "store").glob("*.npz"))
    stores = [s for s in stores if not args.only or re.search(args.only, s.stem)]
    metrics = {p.stem for p in (res / "metrics").glob("*.json")}
    report = {"stores": [], "metrics_without_store": sorted(metrics - {s.stem for s in stores})
              if not args.only else []}
    for s in stores:
        t0 = time.time()
        r = check(s, res, norm)
        report["stores"].append(r)
        print(f"{r['status']:>15}  {r['tag']}  ({time.time() - t0:.0f}s)"
              + (f"  {r['n_mismatch']} mismatching rows" if r.get("n_mismatch") else ""), flush=True)
    n_bad = sum(r["status"] != "ok" for r in report["stores"]) + len(report["metrics_without_store"])
    if report["metrics_without_store"]:
        print("metrics without a store:", report["metrics_without_store"])
    if not args.no_tables:
        steps = [["scripts/make_table.py", "--results", args.results, "--split", "test"]]
        if args.results == "results":
            steps.append(["scripts/summary_report.py"])
            steps.append(["scripts/data_facts.py"])
            if not args.no_bootstrap:   # patient bootstrap + trend strata (~15 min on CPU)
                steps.append(["scripts/paper_analysis.py", "--results", args.results])
                steps.append(["scripts/ablation_analysis.py", "--results", args.results])
        for cmd in steps + [
                    ["scripts/make_paper_assets.py", "--results", args.results]]:
            r = subprocess.run([sys.executable] + cmd, cwd=ROOT)
            report.setdefault("steps", []).append({"cmd": cmd, "returncode": r.returncode})
            n_bad += r.returncode != 0
    report["n_problems"] = n_bad
    atomic_write_json(res / "verify_report.json", report)
    print(f"verify: {len(stores)} stores checked, {n_bad} problems")
    sys.exit(1 if n_bad else 0)


if __name__ == "__main__":
    main()
