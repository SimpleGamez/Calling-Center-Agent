"""llama.cpp `llama-server` client (OpenAI-compatible streaming) + managed server process (D-008)."""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
import sys
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import structlog

log = structlog.get_logger(__name__)


class LlamaCppClient:
    def __init__(self, base_url: str, timeout_s: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.name = f"llama.cpp@{self.base_url}"
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=5.0))

    async def health(self) -> bool:
        try:
            r = await self._client.get(f"{self.base_url}/health", timeout=3)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    async def stream_chat(
        self, messages: list[dict], max_tokens: int = 120, temperature: float = 0.3, json_schema: dict | None = None
    ) -> AsyncIterator[str]:
        body = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if json_schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "out", "schema": json_schema, "strict": True}}
        # Leaving this context (normally or via aclose/cancel) closes the HTTP stream;
        # llama-server stops generating when the client disconnects.
        async with self._client.stream("POST", f"{self.base_url}/v1/chat/completions", json=body) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    return
                ev = json.loads(data)
                for ch in ev.get("choices", []):
                    delta = (ch.get("delta") or {}).get("content")
                    if delta:
                        yield delta

    async def aclose(self) -> None:
        await self._client.aclose()


def find_llama_server(models_dir: Path) -> Path:
    """Prefer a CUDA build when present, then Vulkan, then CPU."""
    exe = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    base = Path(models_dir) / "llama.cpp"
    for flavour in ("cuda", "vulkan", "cpu"):
        for d in sorted(base.glob(f"*-{flavour}"), reverse=True):
            if (d / exe).exists():
                return d / exe
    raise FileNotFoundError(f"llama-server not found under {base} (run: python bench/fetch.py llama.cpp-vulkan)")


def pick_gpu_device(exe: Path) -> str | None:
    """Return the NVIDIA device name (e.g. 'Vulkan1'): Vulkan lists integrated GPUs first."""
    r = subprocess.run([str(exe), "--list-devices"], capture_output=True, text=True, timeout=60)
    devs = re.findall(r"^\s*(\w+?\d+): (.+?) \(", r.stdout + r.stderr, re.M)
    for name, desc in devs:
        if any(k in desc.lower() for k in ("nvidia", "geforce", "rtx", "quadro", "tesla")):
            return name
    return devs[0][0] if devs else None


class LlamaServerProcess:
    def __init__(self, exe: Path, model: Path, port: int = 8090, ctx: int = 4096, threads: int = 4,
                 log_path: Path | None = None, slots: int = 1) -> None:
        self.exe, self.model, self.port, self.ctx, self.threads, self.slots = exe, model, port, ctx, threads, slots
        self.log_path = log_path
        self.proc: subprocess.Popen | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    async def start(self, timeout_s: float = 180) -> None:
        if not self.model.exists():
            raise FileNotFoundError(f"LLM model not found: {self.model} (run: python bench/fetch.py llm.qwen3.5-2b)")
        device = await asyncio.to_thread(pick_gpu_device, self.exe)
        args = [str(self.exe), "-m", str(self.model), "--host", "127.0.0.1", "--port", str(self.port),
                "-ngl", "99", "-c", str(self.ctx), "-np", str(self.slots), "--threads", str(self.threads),
                "--threads-batch", str(self.threads), "--no-webui", "--jinja", "--reasoning", "off", "-fa", "auto", "--no-mmap"]
        if device:
            args += ["--device", device]
        out = open(self.log_path, "w", encoding="utf-8") if self.log_path else subprocess.DEVNULL  # noqa: SIM115
        log.info("llm.server_starting", exe=str(self.exe), model=self.model.name, device=device, port=self.port)
        self.proc = subprocess.Popen(args, stdout=out, stderr=subprocess.STDOUT)
        client = httpx.AsyncClient()
        try:
            loop = asyncio.get_running_loop()
            deadline = loop.time() + timeout_s
            while loop.time() < deadline:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"llama-server exited with code {self.proc.returncode} (log: {self.log_path})")
                try:
                    if (await client.get(f"{self.url}/health", timeout=2)).status_code == 200:
                        log.info("llm.server_ready", port=self.port)
                        return
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.5)
            raise RuntimeError("llama-server did not become healthy in time")
        finally:
            await client.aclose()

    def pid(self) -> int | None:
        return self.proc.pid if self.proc else None

    async def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                await asyncio.to_thread(self.proc.wait, 15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None
