"""Download benchmark models listed in bench/models.yaml into models/.

    python bench/fetch.py                          # everything, in file order
    python bench/fetch.py llm.qwen3.5-2b asr       # selected keys / prefixes, in the order given

Resumable (HTTP Range for URLs, huggingface_hub for HF repos). Finished items are skipped.
Refuses to start if the project disk has less than 30 GB free.
"""

from __future__ import annotations

import shutil
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
MIN_FREE_DISK_GB = 30


def human(n: float) -> str:
    return f"{n / 2**20:,.0f} MB"


def download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": "callcenter-agent-bench"}
    if have:
        headers["Range"] = f"bytes={have}-"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
        if have and r.status != 206:  # server ignored Range: start over
            have = 0
            part.unlink(missing_ok=True)
        total = int(r.headers.get("Content-Length", 0)) + have
        t0, last, got = time.monotonic(), 0.0, have
        with open(part, "ab") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
                got += len(chunk)
                now = time.monotonic()
                if now - last > 5:
                    rate = (got - have) / max(now - t0, 1e-3) / 2**20
                    print(f"  {dest.name}: {human(got)} / {human(total)} ({rate:.1f} MB/s)", flush=True)
                    last = now
    part.replace(dest)
    print(f"  {dest.name}: {human(dest.stat().st_size)} done", flush=True)
    return dest


def extract(archive: Path, into: Path) -> None:
    print(f"  extracting {archive.name}", flush=True)
    into.mkdir(parents=True, exist_ok=True)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            z.extractall(into)
    else:
        with tarfile.open(archive) as t:
            t.extractall(into, filter="data")
    archive.unlink()


def fetch(key: str, item: dict) -> None:
    dest = MODELS / item["dest"]
    marker = dest / f".complete-{key}"
    if marker.exists():
        print(f"[{key}] already present")
        return
    print(f"[{key}] -> {dest.relative_to(ROOT)}", flush=True)
    dest.mkdir(parents=True, exist_ok=True)
    if "hf" in item:
        from huggingface_hub import hf_hub_download, snapshot_download

        if item.get("files"):
            for f in item["files"]:
                print(f"  {item['hf']}/{f}", flush=True)
                hf_hub_download(item["hf"], f, local_dir=dest)
        else:
            snapshot_download(item["hf"], local_dir=dest, allow_patterns=item.get("allow"))
    else:
        urls = item["url"] if isinstance(item["url"], list) else [item["url"]]
        for url in urls:
            a = download(url, dest / url.rsplit("/", 1)[1])
            if a.suffix in (".zip", ".bz2", ".gz"):
                extract(a, dest)
    marker.touch()


def main(selected: list[str]) -> int:
    items: dict = yaml.safe_load((ROOT / "bench" / "models.yaml").read_text(encoding="utf-8"))["items"]
    free_gb = shutil.disk_usage(ROOT).free / 2**30
    if free_gb < MIN_FREE_DISK_GB:
        print(f"Refusing: only {free_gb:.0f} GB free on the project disk (need {MIN_FREE_DISK_GB} GB).")
        return 1
    order: list[str] = []
    for sel in selected or list(items):
        matches = [k for k in items if k == sel or k.startswith(sel + ".") or k.startswith(sel + "-")]
        if not matches:
            print(f"Unknown item {sel!r}. Known: {', '.join(items)}")
            return 2
        order += [m for m in matches if m not in order]
    failed = []
    for key in order:
        try:
            fetch(key, items[key])
        except Exception as e:  # keep going; report at the end
            print(f"[{key}] FAILED: {e}", flush=True)
            failed.append(key)
    print("Failed: " + ", ".join(failed) if failed else "All requested models are present.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
