#!/usr/bin/env python3
"""Create and upload a Zenodo release deposit for LIMUNE using .zenodo.json metadata.

Usage:
    export ZENODO_TOKEN="..."   # Personal access token with deposit:write scope
    python scripts/publish_zenodo.py --sandbox          # dry-run on sandbox.zenodo.org
    python scripts/publish_zenodo.py --include-runs     # upload code/CSV/PDF + 1.9 GB runs_v1.1.tar.gz
    python scripts/publish_zenodo.py --publish          # finalise & mint DOI (irreversible)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _req(url: str, token: str, method: str = "GET", data: bytes | None = None, content_type: str = "application/json"):
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {token}")
    if data is not None:
        req.add_header("Content-Type", content_type)
    try:
        with urllib.request.urlopen(req) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body) if body else {}
    except urllib.error.HTTPError as e:
        err = e.read().decode("utf-8", errors="replace")
        raise SystemExit(f"HTTP {e.code} on {method} {url}:\n{err}") from e


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sandbox", action="store_true", help="Use sandbox.zenodo.org instead of zenodo.org")
    ap.add_argument("--include-runs", action="store_true", help="Also upload the 1.9 GB runs_v1.1.tar.gz archive")
    ap.add_argument("--publish", action="store_true", help="Publish immediately and mint permanent DOI")
    args = ap.parse_args()

    token = os.environ.get("ZENODO_TOKEN")
    if not token:
        sys.exit("Error: ZENODO_TOKEN environment variable is not set. Create a token at https://zenodo.org/account/settings/applications/")

    host = "https://sandbox.zenodo.org" if args.sandbox else "https://zenodo.org"
    meta = json.loads((ROOT / ".zenodo.json").read_text())

    print(f"[zenodo] Creating draft deposit on {host}...")
    dep = _req(f"{host}/api/deposit/depositions", token, method="POST", data=json.dumps({"metadata": meta}).encode())
    dep_id = dep["id"]
    bucket_url = dep["links"]["bucket"]
    prereserve_doi = dep.get("metadata", {}).get("prereserve_doi", {}).get("doi", f"10.5281/zenodo.{dep_id}")
    print(f"[zenodo] Created deposit {dep_id} (pre-reserved DOI: {prereserve_doi})")

    rel = ROOT / "release_artifacts"
    files = [
        rel / "limune-paper-v1.1.1.pdf",
        rel / "results_csv_v1.1.1.tar.gz",
        rel / "figure_npz_v1.1.tar.gz",
        rel / "limune-arxiv-v1.1.1.tar.gz",
        rel / "SHA256SUMS.txt",
    ]
    if args.include_runs:
        files.append(rel / "runs_v1.1.tar.gz")
    for whl in sorted((ROOT / "dist").glob("*")):
        files.append(whl)

    for fp in files:
        if not fp.exists():
            print(f"[zenodo] Skipping missing optional file: {fp.name}")
            continue
        size_mb = fp.stat().st_size / (1024 * 1024)
        print(f"[zenodo] Uploading {fp.name} ({size_mb:.2f} MB)...")
        with fp.open("rb") as fh:
            req = urllib.request.Request(f"{bucket_url}/{fp.name}", data=fh, method="PUT")
            req.add_header("Authorization", f"Bearer {token}")
            req.add_header("Content-Type", "application/octet-stream")
            req.add_header("Content-Length", str(fp.stat().st_size))
            with urllib.request.urlopen(req) as resp:
                resp.read()

    if args.publish:
        pub = _req(f"{host}/api/deposit/depositions/{dep_id}/actions/publish", token, method="POST", data=b"")
        print(f"[zenodo] PUBLISHED! DOI: {pub.get('doi')} -> {pub.get('links', {}).get('record_html')}")
    else:
        print(f"[zenodo] Draft ready for review & 1-click publish: {host}/deposit/{dep_id}")
        print(f"[zenodo] Pre-reserved DOI: {prereserve_doi}")


if __name__ == "__main__":
    main()
