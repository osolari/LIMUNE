"""Run a queue of shell commands on one node, one GPU per slot.

    # 8xA10 node                                      # 4xA10 node
    python scripts/run_queue.py --jobs jobs/phase2_pilot.txt --slots 0 1 2 3 4 5 6 7
    python scripts/run_queue.py --jobs jobs/phase2_pilot.txt --slots 0 1 2 3

Each non-empty, non-comment line of ``--jobs`` is one command, run from the repository root with
``CUDA_VISIBLE_DEVICES`` set to the slot. Both nodes may share one jobs file on a shared file system:
a job is claimed by creating ``<jobs>.claims/<line>`` atomically, so no job runs twice. Logs go to
``<jobs>.logs/<line>.log``. Modelled on xgpo's ``scripts/run_queue.py`` (Ray slots replaced by single
GPUs, since every job here fits on one A10).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def claim(jobs: Path, i: int) -> bool:
    d = jobs.with_suffix(jobs.suffix + ".claims")
    d.mkdir(exist_ok=True)
    try:
        fd = os.open(d / f"{i:05d}", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"{os.uname().nodename} {os.getpid()}\n".encode())
        os.close(fd)
        return True
    except FileExistsError:
        return False


def worker(gpu: str, jobs: Path, lines: list[str], dry: bool) -> None:
    logs = jobs.with_suffix(jobs.suffix + ".logs")
    logs.mkdir(exist_ok=True)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "PYTHONPATH": f"{ROOT / 'src'}:{os.environ.get('PYTHONPATH', '')}"}
    for i, line in enumerate(lines):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if dry:
            print(f"[gpu {gpu}] would run: {line}")
            continue
        if not claim(jobs, i):
            continue
        print(f"[gpu {gpu}] {line}", flush=True)
        with open(logs / f"{i:05d}.log", "w") as log:
            rc = subprocess.call(line, shell=True, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        print(f"[gpu {gpu}] exit {rc}: {line}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=Path, required=True)
    ap.add_argument("--slots", nargs="+", default=["0"], help="GPU indices, one job per GPU at a time")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    lines = a.jobs.read_text().splitlines()
    if a.dry_run:
        worker(a.slots[0], a.jobs, lines, True)
        return
    threads = [threading.Thread(target=worker, args=(g, a.jobs.resolve(), lines, False)) for g in a.slots]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


if __name__ == "__main__":
    main()
