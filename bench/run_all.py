"""Download (if needed) and run every benchmark in sequence, one model at a time.

    python bench/run_all.py            # fetch + tts + asr + llm
    python bench/run_all.py --no-fetch

Each step is a separate process, so memory is fully released between models. Every model load
is preceded by a headroom check (VC_RESERVE_* ; default 20%) and is skipped, not forced, if the
machine does not have room.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

STEPS = [
    ("fetch", [PY, "bench/fetch.py", "tts.kokoro-int8", "asr.nemotron35-160ms", "llama.cpp-vulkan", "llm.qwen3.5-2b"]),
    ("tts", [PY, "bench/tts_bench.py", "kokoro-int8"]),
    ("asr", [PY, "bench/asr_bench.py", "nemotron35-160ms", "--threads=2"]),
    ("llm", [PY, "bench/llm_bench.py", "qwen3.5-2b"]),
]


def main() -> int:
    skip_fetch = "--no-fetch" in sys.argv
    failed = []
    for name, cmd in STEPS:
        if skip_fetch and name == "fetch":
            continue
        print(f"\n######## {name}: {' '.join(Path(c).name if i < 2 else c for i, c in enumerate(cmd))}", flush=True)
        if subprocess.run(cmd, cwd=ROOT).returncode != 0:
            failed.append(name)
            if name == "fetch":
                break
    print("\nResults: bench/results/  |  Summary: docs/BENCHMARKS.md")
    if failed:
        print("Failed steps: " + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
