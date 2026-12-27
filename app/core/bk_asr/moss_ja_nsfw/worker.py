"""Isolated child-process worker and parent client for MossGgmlEngine.

PyQt5 loads its own older MSVC runtime DLLs inside the GUI process. Loading
`llama.cpp b12977` shared libraries in-process after PyQt5 causes an access
violation inside `ggml_backend_load_all_from_path`. Running `MossGgmlEngine`
inside a clean standalone Python worker script (launched by file path so
`app.*` and `PyQt5` are never imported) avoids the DLL conflict completely.

Top-level imports in this module are strictly stdlib-only.
"""

from __future__ import annotations

import collections
import importlib
import json
import os
import subprocess
import sys
import threading
import traceback
import types
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SpanDecodeResult:
    """Subset of `MossDecodeOutput` returned across the worker IPC boundary."""

    text: str
    loop_detected: bool = False
    truncated_at_cap: bool = False
    generated_tokens: int = 0


def resolve_worker_python(executable: str | None = None) -> str:
    """Return a console-capable Python executable for spawning the worker.

    On Windows, GUI launches run under `pythonw.exe`, whose C stdio handles may
    be uninitialized. Prefer sibling `python.exe` (paired with `CREATE_NO_WINDOW`)
    when available.
    """
    exe = executable if executable is not None else sys.executable
    if os.name == "nt":
        exe_path = Path(exe)
        if exe_path.name.lower() == "pythonw.exe":
            sibling = exe_path.with_name("python.exe")
            if sibling.is_file():
                return str(sibling)
    return exe


class SubprocessMossEngine:
    """Parent-side JSON-line IPC client for the isolated MOSS GGML worker."""

    def __init__(
        self,
        runtime_dir: Path | str,
        model_path: Path | str,
        mmproj_path: Path | str,
        gpu_device_index: int = 0,
        allow_non_amd_vulkan: bool = False,
    ) -> None:
        self._lock = threading.Lock()
        self._stderr_lines: collections.deque[str] = collections.deque(maxlen=80)
        self._closed = False

        cmd = [resolve_worker_python(), "-u", str(Path(__file__).resolve())]
        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "bufsize": 1,
            "env": env,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

        self._proc: subprocess.Popen[str] | None = subprocess.Popen(cmd, **popen_kwargs)
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr,
            args=(self._proc.stderr,),
            name="moss-worker-stderr",
            daemon=True,
        )
        self._stderr_thread.start()

        try:
            self._request(
                {
                    "op": "load",
                    "runtime_dir": str(runtime_dir),
                    "model_path": str(model_path),
                    "mmproj_path": str(mmproj_path),
                    "gpu_device_index": int(gpu_device_index),
                    "allow_non_amd_vulkan": bool(allow_non_amd_vulkan),
                }
            )
        except Exception:
            self.close()
            raise

    def _drain_stderr(self, pipe: Any) -> None:
        if pipe is None:
            return
        try:
            for line in pipe:
                stripped = line.rstrip("\r\n")
                if stripped:
                    self._stderr_lines.append(stripped)
        except Exception:
            pass

    def _format_failure(self, detail: str) -> str:
        rc = self._proc.poll() if self._proc is not None else None
        parts = [f"MOSS worker failed: {detail}"]
        if rc is not None:
            parts.append(f"(exit code {rc})")
        tail = list(self._stderr_lines)[-20:]
        if tail:
            parts.append("\n" + "\n".join(tail))
        return " ".join(parts[:2]) + (parts[2] if len(parts) > 2 else "")

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            proc = self._proc
            if proc is None or proc.stdin is None or proc.stdout is None:
                raise RuntimeError("MOSS worker is not running")
            if proc.poll() is not None:
                raise RuntimeError(self._format_failure("process exited unexpectedly"))
            try:
                proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                proc.stdin.flush()
            except OSError as exc:
                raise RuntimeError(self._format_failure(f"write failed: {exc}")) from exc

            raw_line = proc.stdout.readline()
            if not raw_line:
                if proc.poll() is None:
                    try:
                        proc.wait(timeout=1.0)
                    except Exception:
                        pass
                raise RuntimeError(self._format_failure("EOF reading response"))
            try:
                resp = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    self._format_failure(f"invalid JSON response: {raw_line.strip()!r}")
                ) from exc

            if not isinstance(resp, dict):
                raise RuntimeError(self._format_failure(f"unexpected response: {resp!r}"))
            if not resp.get("ok"):
                err_msg = str(resp.get("error") or "unknown error")
                raise RuntimeError(self._format_failure(err_msg))
            return resp

    def transcribe_span(
        self,
        wav_path: Path | str,
        start_s: float,
        end_s: float,
        prompt: str,
        max_new_tokens: int,
    ) -> SpanDecodeResult:
        resp = self._request(
            {
                "op": "transcribe_span",
                "wav_path": str(wav_path),
                "start_s": float(start_s),
                "end_s": float(end_s),
                "prompt": str(prompt),
                "max_new_tokens": int(max_new_tokens),
            }
        )
        return SpanDecodeResult(
            text=str(resp.get("text") or ""),
            loop_detected=bool(resp.get("loop_detected", False)),
            truncated_at_cap=bool(resp.get("truncated_at_cap", False)),
            generated_tokens=int(resp.get("generated_tokens", 0) or 0),
        )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            proc = self._proc
            self._proc = None

        if proc is None:
            return

        try:
            if proc.poll() is None and proc.stdin is not None and not proc.stdin.closed:
                try:
                    proc.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
                    proc.stdin.flush()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=3.0)
        finally:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
            if self._stderr_thread.is_alive():
                self._stderr_thread.join(timeout=1.0)


def _load_wav_slice_f32(wav_path: Path, start_s: float, end_s: float, np_mod: Any) -> Any:
    with wave.open(str(wav_path), "rb") as wf:
        rate = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        total_frames = wf.getnframes()
        if sampwidth != 2 or rate <= 0:
            raise ValueError(f"仅支持 16-bit PCM WAV，当前: rate={rate}, width={sampwidth}")
        f0 = max(0, min(total_frames, int(round(start_s * rate))))
        f1 = max(f0, min(total_frames, int(round(end_s * rate))))
        wf.setpos(f0)
        raw = wf.readframes(f1 - f0)
    samples = np_mod.frombuffer(raw, dtype=np_mod.int16)
    if n_channels > 1:
        samples = samples.reshape(-1, n_channels)[:, 0]
    return samples.astype(np_mod.float32) / 32768.0


def run_worker_stdio_loop() -> int:
    """Child-process entrypoint executing `MossGgmlEngine` over JSON lines."""
    # Preserve raw OS fd 1 exclusively for JSON protocol output, and redirect
    # fd 1 -> fd 2 so any C-level stdout prints from llama.cpp/CUDA cannot
    # corrupt the JSON-line stream.
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    proto_out = os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)

    def _send(obj: dict[str, Any]) -> None:
        proto_out.write(json.dumps(obj, ensure_ascii=False) + "\n")
        proto_out.flush()

    engine = None
    try:
        import numpy as np

        pkg_name = "_moss_ja_nsfw_worker_pkg"
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [str(Path(__file__).resolve().parent)]
            sys.modules[pkg_name] = pkg
        engine_mod = importlib.import_module(f"{pkg_name}.moss_ggml_engine")
        MossGgmlEngine = engine_mod.MossGgmlEngine

        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                op = req.get("op")
                if op == "shutdown":
                    if engine is not None:
                        engine.close()
                        engine = None
                    _send({"ok": True})
                    return 0

                if op == "load":
                    if engine is not None:
                        engine.close()
                        engine = None
                    engine = MossGgmlEngine(
                        runtime_dir=Path(req["runtime_dir"]),
                        model_path=Path(req["model_path"]),
                        mmproj_path=Path(req["mmproj_path"]),
                        gpu_device_index=int(req.get("gpu_device_index", 0)),
                        allow_non_amd_vulkan=bool(req.get("allow_non_amd_vulkan", False)),
                    )
                    _send({"ok": True})
                    continue

                if op == "transcribe_span":
                    if engine is None:
                        raise RuntimeError("MOSS engine is not loaded")
                    audio_f32 = _load_wav_slice_f32(
                        Path(req["wav_path"]),
                        float(req["start_s"]),
                        float(req["end_s"]),
                        np,
                    )
                    if audio_f32.size == 0:
                        _send(
                            {
                                "ok": True,
                                "text": "",
                                "loop_detected": False,
                                "truncated_at_cap": False,
                                "generated_tokens": 0,
                            }
                        )
                        continue
                    out = engine.transcribe(
                        audio_f32,
                        str(req["prompt"]),
                        max_new_tokens=int(req["max_new_tokens"]),
                    )
                    _send(
                        {
                            "ok": True,
                            "text": str(out.text),
                            "loop_detected": bool(out.loop_detected),
                            "truncated_at_cap": bool(out.truncated_at_cap),
                            "generated_tokens": int(out.generated_tokens),
                        }
                    )
                    continue

                raise ValueError(f"Unsupported op: {op!r}")
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                sys.stderr.flush()
                _send({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        return 0
    finally:
        if engine is not None:
            try:
                engine.close()
            except Exception:
                pass
        try:
            proto_out.close()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(run_worker_stdio_loop())
