"""Resumable job queue for training / evaluation runs.

Usage:  python scripts/run_queue.py configs/queues/phase0.yaml [--dry-run] [--only REGEX]

Each job runs as a subprocess, so a CUDA/driver failure cannot take the queue down.
Restarting the queue skips every job whose done marker exists, and training jobs
resume from last.pt.

Queue YAML
  defaults: {runs_root: runs, out: results, retries: 2, chunk: 256}
  jobs:
    - {type: train, config: configs/rssm.yaml, seeds: [0, 1, 2]}
    - {type: eval,  config: configs/rssm.yaml, seeds: [0], splits: [val, test]}
    - {type: cmd,   id: tables, cmd: [python, scripts/make_table.py], done: results/summary.csv}

Failures are classified (gpu_oom, gpu_error, ram_oom, crash, error). gpu_oom, gpu_error,
ram_oom and crash are retried up to `retries` times; on gpu_oom/ram_oom an eval job's
chunk size is halved. Every start/finish/failure goes to logs/queue/events.jsonl with an
nvidia-smi and RAM snapshot; failures also record recent GPU-driver/WHEA (PCIe, memory)
events from the Windows System log. Per-job output: logs/queue/<job id>.log.

Test-set guard: an eval job on split=test is refused if its config has `selection: open`
(a config still being tuned must be evaluated on val only).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs" / "queue"
RETRY_CLASSES = {"gpu_oom", "gpu_error", "ram_oom", "crash"}
PATTERNS = [
    ("gpu_oom", r"CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED"),
    ("gpu_error", r"CUDA error|cudaError|CUBLAS_STATUS|CUDNN_STATUS|device-side assert|"
                  r"illegal memory access|unspecified launch failure|NVML|Xid|"
                  r"no CUDA-capable device|CUDA driver"),
    ("ram_oom", r"MemoryError|Unable to allocate|ArrayMemoryError|paging file is too small|"
                r"DefaultCPUAllocator: not enough memory"),
]
# Windows NTSTATUS exit codes of hard crashes (access violation, stack overflow, ...)
CRASH_CODES = {3221225477, 3221225725, 3221226505, 3221225786, -1073741819, -1073741571}


# ---- snapshots --------------------------------------------------------------------
def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def gpu_snapshot() -> dict:
    q = "name,memory.used,memory.total,temperature.gpu,utilization.gpu,pcie.link.gen.current,pcie.link.width.current"
    try:
        r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20)
        if r.returncode != 0:
            return {"error": (r.stderr or r.stdout).strip()[-300:], "returncode": r.returncode}
        vals = [v.strip() for v in r.stdout.strip().splitlines()[0].split(",")]
        return dict(zip(q.split(","), vals))
    except Exception as e:  # nvidia-smi missing or hung: that itself is informative
        return {"error": repr(e)}


def ram_snapshot() -> dict:
    try:
        import psutil
        vm, sw = psutil.virtual_memory(), psutil.swap_memory()
        return {"ram_used_gb": round(vm.used / 2**30, 2), "ram_total_gb": round(vm.total / 2**30, 2),
                "ram_pct": vm.percent, "swap_pct": sw.percent}
    except Exception as e:
        return {"error": repr(e)}


def system_hw_events(since: dt.datetime) -> list[str]:
    """Recent GPU-driver (nvlddmkm), WHEA (PCIe/memory) and unexpected-shutdown events."""
    if os.name != "nt":
        return []
    ms = max(int((dt.datetime.now() - since).total_seconds() * 1000), 60_000)
    query = ("*[System[(Provider[@Name='nvlddmkm'] or Provider[@Name='Microsoft-Windows-WHEA-Logger'] "
             "or (Provider[@Name='Microsoft-Windows-Kernel-Power'] and EventID=41)) "
             f"and TimeCreated[timediff(@SystemTime) <= {ms}]]]")
    try:
        r = subprocess.run(["wevtutil", "qe", "System", f"/q:{query}", "/f:text", "/c:20", "/rd:true"],
                           capture_output=True, text=True, timeout=30)
        blocks = [b.replace("\x00", "").strip() for b in r.stdout.split("Event[") if b.strip()]
        return [" | ".join(l.strip() for l in b.splitlines() if l.strip()
                           and l.strip().split(":")[0] in ("Date", "Source", "Event ID", "Level", "Description"))[:500]
                for b in blocks]
    except Exception as e:
        return [f"wevtutil failed: {e!r}"]


def log_event(**kw) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    with open(LOGS / "events.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"time": now(), **kw}) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def classify(returncode: int, tail: str) -> str:
    for name, pat in PATTERNS:
        if re.search(pat, tail, re.I):
            return name
    if returncode in CRASH_CODES or returncode < 0:
        return "crash"
    return "error"


# ---- jobs -------------------------------------------------------------------------
def _cfg(path: str) -> dict:
    return yaml.safe_load(open(ROOT / path))


def expand(spec: dict) -> list[dict]:
    d = spec.get("defaults", {})
    jobs = []
    for j in spec["jobs"]:
        j = {**d, **j}
        if j["type"] == "cmd":
            jobs.append({"id": j["id"], "cmd": j["cmd"], "done": j.get("done"),
                         "retries": j.get("retries", 2)})
            continue
        name = _cfg(j["config"])["name"]
        for seed in j.get("seeds", [0]):
            if j["type"] == "train":
                rr = j.get("runs_root", "runs")
                cmd = [sys.executable, "scripts/train.py", "--config", j["config"], "--seed", str(seed),
                       "--runs-root", rr]
                jobs.append({"id": f"train_{name}_seed{seed}" + ("" if rr == "runs" else f"@{Path(rr).name}"),
                             "cmd": cmd, "done": f"{rr}/{name}/seed{seed}/summary.json",
                             "retries": j.get("retries", 2)})
            elif j["type"] == "eval":
                for split in j.get("splits", ["val", "test"]):
                    if split == "test" and _cfg(j["config"]).get("selection") == "open":
                        raise SystemExit(f"refusing test eval of {j['config']}: selection is still open")
                    out, rr = j.get("out", "results"), j.get("runs_root", "runs")
                    cmd = [sys.executable, "scripts/evaluate.py", "--config", j["config"], "--seed",
                           str(seed), "--split", split, "--out", out, "--runs-root", rr,
                           "--chunk", str(j.get("chunk", 256))] + (["--force"] if j.get("force") else [])
                    jobs.append({"id": f"eval_{name}_seed{seed}_{split}" + ("" if out == "results" else f"@{Path(out).name}"),
                                 "cmd": cmd, "done": f"{out}/metrics/{name}_seed{seed}_{split}.json",
                                 "retries": j.get("retries", 2), "force": bool(j.get("force"))})
            else:
                raise ValueError(f"unknown job type {j['type']!r}")
    ids = [j["id"] for j in jobs]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise SystemExit(f"duplicate job ids: {sorted(dup)}")
    return jobs


def is_done(job: dict, started: set) -> bool:
    if job.get("force") and job["id"] not in started:
        return False
    return bool(job.get("done")) and (ROOT / job["done"]).exists()


def run_job(job: dict) -> tuple[int, str, float]:
    LOGS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    with open(LOGS / f"{job['id']}.log", "a", encoding="utf-8", errors="replace") as fh:
        fh.write(f"\n===== {now()}  {' '.join(job['cmd'])}\n")
        fh.flush()
        p = subprocess.Popen(job["cmd"], cwd=ROOT, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, errors="replace")
        tail: list[str] = []
        for line in p.stdout:
            fh.write(line)
            fh.flush()
            tail = (tail + [line])[-200:]
        rc = p.wait()
    return rc, "".join(tail), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("queue")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", default=None, help="regex on job id")
    args = ap.parse_args()
    spec = yaml.safe_load(open(args.queue))
    jobs = [j for j in expand(spec) if not args.only or re.search(args.only, j["id"])]
    qname = Path(args.queue).stem
    t_start = dt.datetime.now()
    started: set = set()
    pending = [j for j in jobs if not is_done(j, started)]
    print(f"queue {qname}: {len(jobs)} jobs, {len(jobs) - len(pending)} done, {len(pending)} to run")
    if args.dry_run:
        for j in jobs:
            print(("  done  " if is_done(j, started) else "  todo  ") + j["id"] + "   " + " ".join(j["cmd"][1:]))
        return
    log_event(event="queue_start", queue=qname, n_jobs=len(jobs), n_pending=len(pending),
              gpu=gpu_snapshot(), ram=ram_snapshot(), hw_events_24h=system_hw_events(t_start - dt.timedelta(days=1)))
    failed = []
    for job in jobs:
        if is_done(job, started):
            continue
        attempt = 0
        while True:
            started.add(job["id"])
            print(f"[{now()}] start {job['id']} (attempt {attempt + 1})", flush=True)
            t_job = dt.datetime.now()
            log_event(event="start", job=job["id"], attempt=attempt + 1, cmd=job["cmd"],
                      gpu=gpu_snapshot(), ram=ram_snapshot())
            rc, tail, sec = run_job(job)
            if rc == 0 and (not job.get("done") or (ROOT / job["done"]).exists()):
                log_event(event="done", job=job["id"], sec=round(sec, 1), gpu=gpu_snapshot(), ram=ram_snapshot())
                print(f"[{now()}] done  {job['id']} ({sec / 60:.1f} min)", flush=True)
                break
            cls = classify(rc, tail) if rc != 0 else "no_done_marker"
            log_event(event="fail", job=job["id"], attempt=attempt + 1, returncode=rc, error_class=cls,
                      sec=round(sec, 1), tail=tail[-3000:], gpu=gpu_snapshot(), ram=ram_snapshot(),
                      hw_events=system_hw_events(t_job))
            print(f"[{now()}] FAIL  {job['id']} rc={rc} class={cls} (see {LOGS / (job['id'] + '.log')})", flush=True)
            attempt += 1
            if cls not in RETRY_CLASSES or attempt > job["retries"]:
                failed.append((job["id"], cls))
                break
            if cls in ("gpu_oom", "ram_oom") and "--chunk" in job["cmd"]:
                i = job["cmd"].index("--chunk") + 1
                job["cmd"][i] = str(max(int(job["cmd"][i]) // 2, 8))
                print(f"  retry with --chunk {job['cmd'][i]}")
            time.sleep(30 if cls in ("gpu_error", "crash") else 5)  # let the driver recover
    log_event(event="queue_end", queue=qname, failed=failed)
    print(f"queue {qname} finished; failed: {failed or 'none'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
