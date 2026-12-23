"""Run a queue of shell commands on one node, one GPU per slot, with optional multi-node sharding.

    # Single 8xA10 node
    python scripts/run_queue.py --jobs jobs/phase2_pilot.txt --slots 0 1 2 3 4 5 6 7
    # Two independent 4xA10 nodes without shared filesystem
    python scripts/run_queue.py --jobs jobs/phase3_dev_main.txt --slots 0 1 2 3 --shard 0/2
    python scripts/run_queue.py --jobs jobs/phase3_dev_main.txt --slots 0 1 2 3 --shard 1/2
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


def _parse_shard(spec: str) -> tuple[int, int]:
    if "/" not in spec:
        return 0, 1
    k_s, n_s = spec.split("/", 1)
    k, n = int(k_s), int(n_s)
    if not (0 <= k < n):
        raise ValueError(f"invalid shard {spec!r}: expected 0 <= k < n")
    return k, n


def worker(gpu: str, jobs: Path, lines: list[str], shard_k: int, shard_n: int, timeout_s: int, dry: bool) -> None:
    logs = jobs.with_suffix(jobs.suffix + ".logs")
    logs.mkdir(exist_ok=True)
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": gpu,
        "PYTHONPATH": f"{ROOT / 'src'}:{os.environ.get('PYTHONPATH', '')}",
    }
    cmd_idx = -1
    for i, line in enumerate(lines):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        cmd_idx += 1
        if (cmd_idx % shard_n) != shard_k:
            continue
        if dry:
            print(f"[gpu {gpu}] would run (#{i}): {line}")
            continue
        if not claim(jobs, i):
            continue
        print(f"[gpu {gpu}] {line}", flush=True)
        with open(logs / f"{i:05d}.log", "w") as log:
            try:
                res = subprocess.run(
                    line, shell=True, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                    timeout=timeout_s if timeout_s > 0 else None,
                )
                rc = res.returncode
            except subprocess.TimeoutExpired:
                log.write(f"\nTIMEOUT after {timeout_s}s\n")
                rc = 124
        print(f"[gpu {gpu}] exit {rc}: {line}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=Path, required=True)
    ap.add_argument("--slots", nargs="+", default=["0"], help="GPU indices, one job per GPU at a time")
    ap.add_argument("--shard", default="0/1", help="k/n shard index across independent multi-node workers")
    ap.add_argument("--timeout", type=int, default=3600, help="per-job timeout in seconds (0 disables)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    shard_k, shard_n = _parse_shard(a.shard)
    lines = a.jobs.read_text().splitlines()
    if a.dry_run:
        worker(a.slots[0], a.jobs, lines, shard_k, shard_n, a.timeout, True)
        return
    threads = [
        threading.Thread(target=worker, args=(g, a.jobs.resolve(), lines, shard_k, shard_n, a.timeout, False))
        for g in a.slots
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


if __name__ == "__main__":
    main()
