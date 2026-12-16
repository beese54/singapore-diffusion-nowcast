#!/usr/bin/env python3
"""
run_overnight_test2.py -- Run the rest of Test 2 unattended, sharing the laptop with other
programs (tasks/plan_test2_replication.md S1, S2, amendments 4 and 5).

Steps run one at a time, in order. Each step's own script is resumable (forecast caches are
checkpointed every 25 forecasts; drain-benchmark forecasts are cached per storm day), so a
step that is stopped loses at most a few minutes.

Sharing memory with other programs (Windows commit charge, the limit that ran out on 5 Nov):
  - a step starts only when at least START_GB of commit is free;
  - while it runs, if free commit stays below YIELD_GB for two checks in a row, the step is
    stopped (it gives the memory back), and restarted once START_GB is free again;
  - a step that fails on its own is retried RETRIES times, 5 min apart, then marked failed;
    later steps that do not need it still run.
A finished step writes logs/overnight/<name>.done and is skipped on a re-launch.
A lock (logs/overnight/runner.lock) stops a second runner. Log: logs/overnight/runner.log.

Usage (detached, survives the Claude session):
    powershell -Command "Start-Process python -ArgumentList '-u','scripts/run_overnight_test2.py' -WindowStyle Hidden"
    python scripts/run_overnight_test2.py --status
    python scripts/run_overnight_test2.py --plan junctions [--status]   (tasks/plan_junctions.md)
"""

import argparse
import ctypes
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / "logs" / "overnight"
LOG = DIR / "runner.log"
LOCK = DIR / "runner.lock"
START_GB, YIELD_GB, CHECK_S, RETRIES = 5.5, 0.5, 15, 3
PY = sys.executable
CK = "checkpoints/nowcaster"
DRAIN_END = "2026-12-14T15:55"            # UTC = 14 Dec 23:55 SGT (amendment 5)

STEPS = [  # (name, command, needs)
    ("lead60", ["scripts/evaluate_probabilistic.py", "--checkpoint", f"{CK}/lead60_warm/ckpt_step_100000.pt",
                "--split", "test2", "--n-samples", "400"], []),
    ("lead90", ["scripts/evaluate_probabilistic.py", "--checkpoint", f"{CK}/lead90_warm/ckpt_step_100000.pt",
                "--split", "test2", "--n-samples", "400"], []),
    ("drain7000", ["scripts/drain_alert_benchmark.py", "--seed", "7000", "--end", DRAIN_END,
                   "--out", "results/test2/drain_alert_benchmark_seed7000.json"], []),
    ("drain8000", ["scripts/drain_alert_benchmark.py", "--seed", "8000", "--end", DRAIN_END,
                   "--out", "results/test2/drain_alert_benchmark_seed8000.json"], []),
    ("drain_verdicts", ["scripts/score_drain_d.py"], ["drain7000", "drain8000"]),
    ("replication", ["scripts/score_test2.py"], ["lead60", "lead90"]),
]

# --plan junctions: the junction sensitivity check (tasks/plan_junctions.md, section 2)
JR = "results/test2/drain_alert_benchmark_junctions_seed{}.json"
PLANS = {
    "test2": ("overnight", STEPS),
    "junctions": ("overnight_junctions", [
        ("eval_dataset", ["scripts/build_flood_eval_dataset.py"], []),
        ("drain7000j", ["scripts/drain_alert_benchmark.py", "--junctions", "--seed", "7000", "--end", DRAIN_END,
                        "--out", JR.format(7000)], ["eval_dataset"]),
        ("drain8000j", ["scripts/drain_alert_benchmark.py", "--junctions", "--seed", "8000", "--end", DRAIN_END,
                        "--out", JR.format(8000)], ["eval_dataset"]),
        ("drain_verdicts_j", ["scripts/score_drain_d.py", "--junctions"], ["drain7000j", "drain8000j"]),
        ("lead_curve_j", ["scripts/lead_curve.py", "--junctions"], ["drain7000j", "drain8000j"]),
        ("warning_rules_j", ["scripts/warning_rules.py", "--junctions"], ["drain7000j", "drain8000j"]),
        ("junctions_summary", ["scripts/score_junctions.py"],
         ["drain_verdicts_j", "lead_curve_j", "warning_rules_j"]),
    ]),
}


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def free_commit_gb():
    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPageFile / 2**30


def log(msg):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def pid_alive(pid):
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return str(pid) in out


def wait_for_memory(name):
    waited = 0
    while free_commit_gb() < START_GB:
        if waited % 600 == 0:
            log(f"{name}: waiting for {START_GB:.0f} GB free commit (now {free_commit_gb():.1f} GB)")
        time.sleep(60)
        waited += 60


def run_step(name, args):
    """0 = done, 1 = failed on its own, 2 = stopped to give memory back."""
    out = (DIR / f"{name}.out").open("a", encoding="utf-8")
    p = subprocess.Popen([PY, "-W", "ignore", "-u", *args], cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
    low = 0
    while p.poll() is None:
        time.sleep(CHECK_S)
        low = low + 1 if free_commit_gb() < YIELD_GB else 0
        if low >= 2:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
            p.wait()
            out.close()
            return 2
    out.close()
    return 0 if p.returncode == 0 else 1


def status():
    for name, _, _ in STEPS:
        s = "done" if (DIR / f"{name}.done").exists() else "FAILED" if (DIR / f"{name}.failed").exists() else "-"
        print(f"  {name:15s} {s}")
    print(f"  free commit {free_commit_gb():.1f} GB")
    if LOG.exists():
        print("".join(LOG.read_text(encoding="utf-8").splitlines(keepends=True)[-8:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--plan", choices=sorted(PLANS), default="test2")
    a = ap.parse_args()
    global DIR, LOG, LOCK, STEPS
    sub, STEPS = PLANS[a.plan]
    DIR = ROOT / "logs" / sub
    LOG, LOCK = DIR / "runner.log", DIR / "runner.lock"
    if a.status:
        return status()
    DIR.mkdir(parents=True, exist_ok=True)
    if LOCK.exists():
        pid = LOCK.read_text().strip()
        if pid.isdigit() and pid_alive(int(pid)):
            sys.exit(f"another runner is active (pid {pid})")
    LOCK.write_text(str(os.getpid()))
    try:
        log(f"runner started, pid {os.getpid()}, python {PY}")
        for name, args, needs in STEPS:
            if (DIR / f"{name}.done").exists():
                continue
            if any(not (DIR / f"{n}.done").exists() for n in needs):
                log(f"{name}: skipped, needs {needs}")
                continue
            fails, yields = 0, 0
            while True:
                wait_for_memory(name)
                log(f"{name}: start (free commit {free_commit_gb():.1f} GB)")
                t0 = time.time()
                rc = run_step(name, args)
                mins = (time.time() - t0) / 60
                if rc == 0:
                    (DIR / f"{name}.done").write_text(datetime.now().isoformat())
                    log(f"{name}: done in {mins:.0f} min")
                    break
                if rc == 2:
                    yields += 1
                    log(f"{name}: stopped after {mins:.0f} min to give memory back (yield {yields}); "
                        "will resume")
                    time.sleep(120)
                    continue
                fails += 1
                log(f"{name}: failed after {mins:.0f} min (attempt {fails}); see {DIR.relative_to(ROOT)}/{name}.out")
                if fails > RETRIES:
                    (DIR / f"{name}.failed").write_text(datetime.now().isoformat())
                    break
                time.sleep(300)
        done = all((DIR / f"{n}.done").exists() for n, _, _ in STEPS)
        (DIR / "FINISHED").write_text("all done" if done else "finished with failures")
        log("runner finished: " + ("all steps done" if done else "some steps failed or were skipped"))
    finally:
        LOCK.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
