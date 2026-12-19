"""Concurrent, resumable S3 downloader for OpenNeuro BIDS eye-tracking subsets.

Downloads ONLY pupil/eyetrack JSON/TSV and task events TSV (never EEG/ECG).
Supports both ds007169 (n-back, 4 difficulties) and ds007262 (arithmetic, 8 levels).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import time
import urllib.request
from pathlib import Path
from typing import List, Tuple

S3_BASE = "https://s3.amazonaws.com/openneuro.org"

DATASETS = {
    "ds007169": {
        "task": "nback",
        "subjects": [
            "sub-001", "sub-002", "sub-003", "sub-004", "sub-005", "sub-006",
            "sub-007", "sub-008", "sub-009", "sub-010", "sub-011", "sub-012",
            "sub-014", "sub-015", "sub-016", "sub-018", "sub-019", "sub-020",
        ],
        "meta_files": ["dataset_description.json", "participants.tsv", "participants.json", "task-nback_events.json", "README"],
    },
    "ds007262": {
        "task": "arithmetic",
        "subjects": [
            "sub-001", "sub-003", "sub-004", "sub-005", "sub-006", "sub-007",
            "sub-008", "sub-009", "sub-010", "sub-011", "sub-012", "sub-013",
            "sub-014", "sub-015", "sub-016", "sub-018", "sub-019", "sub-020",
        ],
        "meta_files": ["dataset_description.json", "participants.tsv", "participants.json", "task-arithmetic_events.json", "README.md"],
    },
}


def download_one(url: str, dest: Path, min_bytes: int = 100, retries: int = 4) -> Tuple[str, bool, int]:
    if dest.exists() and dest.stat().st_size >= min_bytes:
        # Check Content-Length quickly if possible for large TSVs
        if dest.stat().st_size > 1_000_000:
            try:
                req = urllib.request.Request(url, method="HEAD")
                with urllib.request.urlopen(req, timeout=15) as r:
                    cl = int(r.headers.get("Content-Length", "0"))
                if cl == 0 or dest.stat().st_size == cl:
                    return (dest.name, True, dest.stat().st_size)
            except Exception:
                return (dest.name, True, dest.stat().st_size)
        else:
            return (dest.name, True, dest.stat().st_size)

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=90) as resp, open(tmp, "wb") as out:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            sz = tmp.stat().st_size
            if sz >= min_bytes:
                tmp.replace(dest)
                return (dest.name, True, sz)
        except Exception as e:
            if attempt == retries:
                print(f"  FAILED {dest.name}: {e}")
            time.sleep(1.5 * attempt)
    if tmp.exists():
        tmp.unlink(missing_ok=True)
    return (dest.name, False, 0)


def build_jobs(ds_id: str, out_root: Path) -> List[Tuple[str, Path, int]]:
    spec = DATASETS[ds_id]
    task = spec["task"]
    base = out_root / ds_id
    jobs: List[Tuple[str, Path, int]] = []
    for mf in spec["meta_files"]:
        jobs.append((f"{S3_BASE}/{ds_id}/{mf}", base / mf, 50))
    for sub in spec["subjects"]:
        jobs.append((f"{S3_BASE}/{ds_id}/{sub}/pupil/{sub}_task-{task}_eyetrack.json", base / sub / "pupil" / f"{sub}_task-{task}_eyetrack.json", 100))
        jobs.append((f"{S3_BASE}/{ds_id}/{sub}/pupil/{sub}_task-{task}_pupil.tsv", base / sub / "pupil" / f"{sub}_task-{task}_pupil.tsv", 1_000_000))
        jobs.append((f"{S3_BASE}/{ds_id}/{sub}/eeg/{sub}_task-{task}_events.tsv", base / sub / "eeg" / f"{sub}_task-{task}_events.tsv", 1000))
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=list(DATASETS.keys()), default="ds007169")
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parents[1] / "data" / "raw"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    jobs = build_jobs(args.dataset, Path(args.out_dir))
    print(f"Syncing {args.dataset}: {len(jobs)} files with {args.workers} workers...")
    ok_cnt = 0
    total_bytes = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(download_one, u, d, mb): d.name for (u, d, mb) in jobs}
        for fut in concurrent.futures.as_completed(futs):
            name, ok, sz = fut.result()
            if ok:
                ok_cnt += 1
                total_bytes += sz
                if sz > 1_000_000:
                    print(f"  OK {name} ({sz/1e6:.2f} MB)")
            else:
                print(f"  MISS {name}")
    print(f"Done: {ok_cnt}/{len(jobs)} files verified, total {total_bytes/1e6:.2f} MB")


if __name__ == "__main__":
    main()
