"""Throttled downloader for the ISU-Challenge dataset (base + extended branches).

snapshot_download re-resolves every file on each retry and runs into the Hub's
5000-resolver-requests-per-5-minutes quota, so this lists the repo once, then fetches only
missing files at a bounded request rate, verifying sizes and LFS sha256 digests.

Usage: python -I src/download_data.py <data_root>
"""
import hashlib
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests
from huggingface_hub import HfApi, get_token

REPO = "ISU-Test/isu-challenge-dataset"
FOLDERS = {"main": ["labels", "real", "images", "instance_seg"],
           "extended": ["labels", "images"]}
ROOT_FILES = ["README.md", "scene_manifest.json"]
MAX_RATE = 8.0  # requests per second, well below 5000 per 5 minutes
_lock = threading.Lock()
_next_slot = [0.0]


def throttle():
    with _lock:
        now = time.monotonic()
        slot = max(now, _next_slot[0])
        _next_slot[0] = slot + 1.0 / MAX_RATE
    time.sleep(max(0.0, slot - now))


def list_files(api, revision):
    sha = api.dataset_info(REPO, revision=revision).sha
    entries = []
    for folder in FOLDERS[revision]:
        for item in api.list_repo_tree(REPO, repo_type="dataset", revision=sha, path_in_repo=folder, recursive=True):
            if hasattr(item, "size") and item.size is not None and not item.path.endswith(".DS_Store"):
                entries.append((item.path, item.size, item.lfs.sha256 if item.lfs else None))
    for item in api.get_paths_info(REPO, ROOT_FILES, repo_type="dataset", revision=sha):
        entries.append((item.path, item.size, item.lfs.sha256 if item.lfs else None))
    return sha, entries


def fetch(session, sha, path, size, digest, target):
    dest = os.path.join(target, path)
    if os.path.exists(dest) and os.path.getsize(dest) == size:
        return "skip"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{sha}/{path}"
    for attempt in range(20):
        throttle()
        try:
            response = session.get(url, timeout=120)
        except requests.RequestException:
            time.sleep(10)
            continue
        if response.status_code == 429:
            time.sleep(60)
            continue
        if response.status_code != 200:
            time.sleep(10)
            continue
        data = response.content
        if len(data) != size or (digest and hashlib.sha256(data).hexdigest() != digest):
            time.sleep(5)
            continue
        with open(dest + ".part", "wb") as handle:
            handle.write(data)
        os.replace(dest + ".part", dest)
        return "ok"
    return "fail"


def main(root):
    api = HfApi()
    session = requests.Session()
    token = get_token()
    if token:
        session.headers["authorization"] = f"Bearer {token}"
    for revision, folder in (("main", "hf-main"), ("extended", "hf-extended")):
        target = os.path.join(root, folder)
        sha, entries = list_files(api, revision)
        # small files first so labels are complete early
        entries.sort(key=lambda e: (e[1] > 200_000, e[0]))
        print(f"{revision}@{sha[:10]}: {len(entries)} files, {sum(e[1] for e in entries)/1e9:.2f} GB", flush=True)
        counts = {"skip": 0, "ok": 0, "fail": 0}
        with ThreadPoolExecutor(8) as pool:
            for i, status in enumerate(pool.map(lambda e: fetch(session, sha, *e, target), entries), 1):
                counts[status] += 1
                if i % 250 == 0 or i == len(entries):
                    print(f"  {revision} {i}/{len(entries)} {counts}", flush=True)
        if counts["fail"]:
            print(f"WARNING {revision}: {counts['fail']} files failed; rerun to resume", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
