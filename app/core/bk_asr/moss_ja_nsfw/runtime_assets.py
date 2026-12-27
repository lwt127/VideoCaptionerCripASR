"""Asset discovery and SHA-256-verified downloader for MOSS-Transcribe-Diarize-JA-NSFW.

Reuses weights and the pinned `llama.cpp b12977` shared libraries from an existing
`jav-sub` installation when available so nothing needs to be downloaded twice.

Adapted from jaykwok/jav-sub (Apache License 2.0, Copyright 2026 Jay).
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable

from .moss_spec import (
    DEFAULT_ASR_MMPROJ_FILE,
    DEFAULT_ASR_MMPROJ_SHA256,
    DEFAULT_ASR_MODEL_FILE,
    DEFAULT_ASR_MODEL_REPO,
    DEFAULT_ASR_MODEL_REVISION,
    DEFAULT_ASR_MODEL_SHA256,
)

LLAMACPP_CUDA_ARCHIVE_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/b12977/"
    "llama-b12977-bin-win-cuda-13.5-x64.zip"
)
LLAMACPP_CUDA_ARCHIVE_SHA256 = (
    "9498ee96fc0f1864422d0d9cc82edb0d5e604e3dc1b4dc80560d356a5d623a6e"
)
LLAMACPP_CUDART_ARCHIVE_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/b12977/"
    "cudart-llama-bin-win-cuda-13.5-x64.zip"
)
LLAMACPP_CUDART_ARCHIVE_SHA256 = (
    "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba"
)
LLAMACPP_VULKAN_ARCHIVE_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/b12977/"
    "llama-b12977-bin-win-vulkan-x64.zip"
)
LLAMACPP_VULKAN_ARCHIVE_SHA256 = (
    "7eb25d19b6279242eadcd6bca45a1ffb2660b7de7fe074014ae6e2dc739c511f"
)

HF_BASE_URL = (
    f"https://huggingface.co/{DEFAULT_ASR_MODEL_REPO}/resolve/{DEFAULT_ASR_MODEL_REVISION}"
)
MODEL_DOWNLOAD_URL = f"{HF_BASE_URL}/{DEFAULT_ASR_MODEL_FILE}"
MMPROJ_DOWNLOAD_URL = f"{HF_BASE_URL}/{DEFAULT_ASR_MMPROJ_FILE}"

_REQUIRED_BASE_DLLS = ("ggml.dll", "ggml-base.dll", "llama.dll")
_REQUIRED_CUDA_DLLS = ("ggml-cuda.dll", "cublas64_13.dll")
_REQUIRED_VULKAN_DLLS = ("ggml-vulkan.dll",)


def _candidate_model_roots(model_root: Path) -> list[Path]:
    roots: list[Path] = [Path(model_root)]
    env_jav_sub = os.environ.get("JAV_SUB_ROOT", "").strip()
    if env_jav_sub:
        roots.append(Path(env_jav_sub) / "models")
    roots.append(Path.home() / "Desktop" / "jav-sub" / "models")
    return roots


def _nonempty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def find_existing_moss_pair(model_root: Path) -> tuple[Path, Path] | None:
    """Locate existing `(model.gguf, mmproj.gguf)` in local or `jav-sub` model dirs."""
    search_dirs: list[Path] = []
    for root in _candidate_model_roots(model_root):
        search_dirs.append(root / "moss-ja-nsfw")
        search_dirs.append(root)
        managed_root = root / "asr-managed"
        if managed_root.is_dir():
            for child in sorted(managed_root.iterdir(), reverse=True):
                if child.is_dir():
                    search_dirs.append(child)
    for d in search_dirs:
        m = d / DEFAULT_ASR_MODEL_FILE
        p = d / DEFAULT_ASR_MMPROJ_FILE
        if _nonempty_file(m) and _nonempty_file(p):
            return (m, p)
    return None


def find_existing_llama_runtime(model_root: Path, backend: str = "cuda") -> Path | None:
    """Locate existing `llama.cpp` shared-library dir matching the requested backend."""
    required = _REQUIRED_BASE_DLLS + (
        _REQUIRED_VULKAN_DLLS if backend == "vulkan" else _REQUIRED_CUDA_DLLS
    )
    for root in _candidate_model_roots(model_root):
        rt = root / "runtime" / "llama-cpp"
        if rt.is_dir() and all((rt / dll).is_file() for dll in required):
            return rt
    return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest().lower()


def _download_verified_file(
    url: str,
    dest: Path,
    expected_sha256: str,
    label: str,
    progress_cb: Callable[[int, str], None],
    pct_start: int = 0,
    pct_end: int = 100,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "VideoCaptioner-MOSS-JA-NSFW"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        h = hashlib.sha256()
        with tmp.open("wb") as out:
            while chunk := resp.read(1024 * 512):
                out.write(chunk)
                h.update(chunk)
                done += len(chunk)
                if total > 0:
                    frac = min(1.0, done / total)
                    pct = pct_start + int(frac * (pct_end - pct_start))
                    progress_cb(pct, f"下载 {label} ({done / 1048576:.1f} / {total / 1048576:.1f} MB)")
    digest = h.hexdigest().lower()
    if expected_sha256 and digest != expected_sha256.lower():
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{label} SHA-256 校验失败: {digest} != {expected_sha256}")
    os.replace(tmp, dest)
    return dest


def _download_and_extract_zip(
    url: str,
    expected_sha256: str,
    dest_dir: Path,
    label: str,
    progress_cb: Callable[[int, str], None],
    pct_start: int,
    pct_end: int,
) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp_d:
        zip_path = Path(tmp_d) / "archive.zip"
        _download_verified_file(
            url, zip_path, expected_sha256, label, progress_cb, pct_start, pct_end
        )
        with zipfile.ZipFile(zip_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                target = (dest_dir / Path(info.filename).name).resolve()
                if not target.is_relative_to(dest_dir.resolve()):
                    raise RuntimeError(f"压缩包包含非法路径: {info.filename}")
                with zf.open(info, "r") as src, target.open("wb") as out:
                    shutil.copyfileobj(src, out, length=512 * 1024)


def ensure_moss_ja_nsfw_assets(
    model_root: Path,
    *,
    use_vulkan: bool = False,
    callback: Callable[[int, str], None] | None = None,
) -> tuple[Path, Path, Path]:
    """Return `(runtime_dir, model_path, mmproj_path)`, downloading only what is missing."""
    cb = callback or (lambda _pct, _msg: None)
    backend = "vulkan" if use_vulkan else "cuda"

    runtime_dir = find_existing_llama_runtime(model_root, backend=backend)
    if runtime_dir is None:
        target_rt = Path(model_root) / "runtime" / "llama-cpp"
        if backend == "vulkan":
            cb(2, "正在下载 llama.cpp Vulkan 推理运行库…")
            _download_and_extract_zip(
                LLAMACPP_VULKAN_ARCHIVE_URL,
                LLAMACPP_VULKAN_ARCHIVE_SHA256,
                target_rt,
                "llama.cpp Vulkan",
                cb,
                2,
                10,
            )
        else:
            cb(2, "正在下载 llama.cpp CUDA 13 推理运行库…")
            _download_and_extract_zip(
                LLAMACPP_CUDA_ARCHIVE_URL,
                LLAMACPP_CUDA_ARCHIVE_SHA256,
                target_rt,
                "llama.cpp CUDA 13",
                cb,
                2,
                6,
            )
            _download_and_extract_zip(
                LLAMACPP_CUDART_ARCHIVE_URL,
                LLAMACPP_CUDART_ARCHIVE_SHA256,
                target_rt,
                "cudart 13",
                cb,
                6,
                10,
            )
        runtime_dir = target_rt

    pair = find_existing_moss_pair(model_root)
    if pair is None:
        target_dir = Path(model_root) / "moss-ja-nsfw"
        m_path = target_dir / DEFAULT_ASR_MODEL_FILE
        p_path = target_dir / DEFAULT_ASR_MMPROJ_FILE
        if not _nonempty_file(m_path):
            _download_verified_file(
                MODEL_DOWNLOAD_URL,
                m_path,
                DEFAULT_ASR_MODEL_SHA256,
                "MOSS-JA-NSFW 模型",
                cb,
                10,
                22,
            )
        if not _nonempty_file(p_path):
            _download_verified_file(
                MMPROJ_DOWNLOAD_URL,
                p_path,
                DEFAULT_ASR_MMPROJ_SHA256,
                "MOSS-JA-NSFW mmproj",
                cb,
                22,
                30,
            )
        pair = (m_path, p_path)

    return runtime_dir, pair[0], pair[1]
