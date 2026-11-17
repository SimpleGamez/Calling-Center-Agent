"""Small dev helper used by run.bat: wait for the server, show status, stop it.

    python scripts/devctl.py wait --port 8080 --timeout 30
    python scripts/devctl.py running --port 8080      # exit 0 if healthy
    python scripts/devctl.py resources --port 8080
    python scripts/devctl.py stop
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

import psutil


def _get(port: int, path: str, timeout: float = 5):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as r:
        return r.status, json.loads(r.read().decode() or "{}")


def healthy(port: int) -> bool:
    try:
        # Windows retries refused localhost connects for ~2 s, so allow 3 s.
        return _get(port, "/healthz", timeout=3)[0] == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def cmd_wait(a) -> int:
    deadline = time.monotonic() + a.timeout
    while time.monotonic() < deadline:
        if healthy(a.port):
            print(f"Server is up on port {a.port}.")
            return 0
        time.sleep(0.5)
    print(f"Server did not become healthy on port {a.port} within {a.timeout:.0f}s. Check the server window for errors.")
    return 1


def cmd_running(a) -> int:
    return 0 if healthy(a.port) else 1


def cmd_resources(a) -> int:
    if not healthy(a.port):
        print(f"  Server is not running on port {a.port}. Start it first (run.bat start).")
        return 1
    try:
        _, res = _get(a.port, "/resources")
        try:
            _, ready = _get(a.port, "/readyz")
        except urllib.error.HTTPError as e:  # 503 = refusing new calls
            ready = json.loads(e.read().decode() or "{}")
    except (urllib.error.URLError, OSError) as e:
        print(f"Could not reach server on port {a.port}: {e}")
        return 1
    b, s = res["budget"], res["sample"]
    plan = res.get("model_plan", {})
    print(f"  Profile            : {res['profile']}")
    print(f"  Pressure           : {res['level']}   ready for calls: {ready.get('ready')} {ready.get('reason') or ''}")
    print(f"  CPUs allowed       : {b['cpus_allowed']}   (new calls refused above {b['cpu_limit_pct']:.0f}% system CPU)")
    print(f"  System CPU now     : {s.get('cpu_ema_pct', 0):.0f}%   agent process: {s.get('proc_cpu_pct', 0):.1f}%")
    print(f"  RAM available      : {s.get('ram_available_mb', 0)} MB   (kept free: {b['ram_min_available_mb']} MB)   agent: {s.get('proc_rss_mb', 0)} MB")
    if s.get("ram_available_mb", 0) < b["ram_min_available_mb"] * 1.15:
        print("  NOTE               : free RAM is close to the reserve; other apps are using most of it.")
    if s.get("vram_total_mb"):
        print(f"  GPU memory used    : {s['vram_used_mb']} / {s['vram_total_mb']} MB   (budget {b['vram_budget_mb']} MB)")
    if plan:
        status = "fits" if plan.get("fits") else f"DOES NOT FIT: {plan.get('problems')}"
        extra = f" ({plan['vram_plan_mb']} MB GPU, {plan['ram_plan_mb']} MB RAM)" if plan.get("fits") else ""
        note = "" if plan.get("enforced", True) and plan.get("fits") else "  [info only: AI models are not loaded yet]"
        print(f"  Model plan (AI)    : {status}{extra}{note}")
    return 0


def _server_procs():
    me = os.getpid()
    for p in psutil.process_iter(["pid", "cmdline", "name"]):
        if p.info["pid"] == me:
            continue
        cmd = " ".join(p.info["cmdline"] or [])
        if "devctl.py" in cmd:
            continue
        if "voicecore.server" in cmd or cmd.rstrip().endswith("voicecore.exe"):
            yield p


def cmd_stop(a) -> int:
    procs = list(_server_procs())
    if not procs:
        print("No running voice-core server found.")
        return 0
    for p in procs:
        try:
            p.terminate()
        except psutil.Error:
            pass
    _, alive = psutil.wait_procs(procs, timeout=5)
    for p in alive:
        try:
            p.kill()
        except psutil.Error:
            pass
    print(f"Stopped {len(procs)} server process(es).")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("wait", "running", "resources"):
        sp = sub.add_parser(name)
        sp.add_argument("--port", type=int, default=8080)
        if name == "wait":
            sp.add_argument("--timeout", type=float, default=30)
    sub.add_parser("stop")
    a = ap.parse_args()
    sys.exit({"wait": cmd_wait, "running": cmd_running, "resources": cmd_resources, "stop": cmd_stop}[a.cmd](a))


if __name__ == "__main__":
    main()
