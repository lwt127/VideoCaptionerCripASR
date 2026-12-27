import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from ...config import BIN_PATH, MODEL_PATH
from ..utils.logger import setup_logger
from .asr_data import ASRData, ASRDataSeg
from .base import BaseASR
from .crisp_asr_catalog import CRISP_ASR_HF_REPOS, CRISP_ASR_WHISPER_HF_REPOS
from .crisp_asr_licenses import accepted_license_tag
from .crisp_asr_options import (
    ENGINE_FLAVORS,
    SEPARATION_BACKENDS,
    SEPARATION_STEMS,
    TRANSCRIPT_MODES,
    alignment_args,
)

logger = setup_logger("crisp_asr")

# CrispASR 二进制目录（随应用打包在 resource/bin/CrispASR 下）
CRISP_ASR_BIN = Path(BIN_PATH) / "CrispASR" / "crispasr.exe"

# 期望的最低引擎版本；低于该版本的本地引擎会被自动升级（下载 v0.8.61）。
# 与 crisp_asr_download_thread.CRISP_ASR_PINNED_TAG 保持一致。
CRISP_ASR_MIN_VERSION = (0, 8, 61)

# CrispASR 引擎内部把解码后的采样点数量强转为 32 位有符号 int
# （examples/cli/crispasr_run.cpp: `(int)samples.size()`）。解码后统一为
# 16kHz，因此超过 2^31 / 16000 ≈ 134217.7 秒（约 37.28 小时）的音频会导致
# 该值溢出为负数，从而报 "no speech detected" 甚至直接崩溃/读取失败。
# 引擎的公开 C ABI（crispasr.h）以 `int n_samples` 贯穿所有后端，无法在
# 应用侧修复；因此对确实超过该上限的超长音频，改为在 Python 侧「按静音点」
# 切分（ffmpeg silencedetect，绝不在语句中间切割），逐段转录后拼接时间轴，
# 从而规避引擎限制且不产生断句质量损失。阈值取 36 小时（留安全余量）。
CRISPASR_MAX_SINGLE_RUN_SECONDS = 36 * 3600  # 129600s


def cuda_available() -> bool:
    """检测系统是否有可用的 NVIDIA GPU（通过 nvidia-smi）。"""
    if shutil.which("nvidia-smi") is None:
        return False
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        return r.returncode == 0 and bool(r.stdout.strip())
    except Exception:
        return False


def engine_supports_cuda(exe_path) -> bool:
    """运行 crispasr --version，判断是否包含 CUDA（不把 Vulkan 当作 CUDA）。"""
    try:
        r = subprocess.run(
            [str(exe_path), "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        out = (r.stdout or "") + (r.stderr or "")
        # 形如 "ggml backends : cpu" 或 "... cuda ..."
        for line in out.splitlines():
            if "backends" in line.lower():
                low = line.lower()
                return r.returncode == 0 and "cuda" in low
        return False
    except Exception:
        return False


def engine_version(exe_path) -> tuple[int, int, int] | None:
    """运行 crispasr --version，解析引擎版本号为 (major, minor, patch)。

    解析失败返回 None。用于判断本地引擎是否需要升级到目标版本。
    """
    try:
        r = subprocess.run(
            [str(exe_path), "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        out = (r.stdout or "") + (r.stderr or "")
        # 兼容 "version : 0.8.8"、"crispasr 0.8.8 (...)" 等多种输出格式
        if r.returncode != 0:
            return None
        m = re.search(r"(?:version\s*[:=]?\s*|crispasr\s+)v?(\d+)\.(\d+)\.(\d+)", out, re.IGNORECASE)
        if not m:
            m = re.search(r"\b(\d+)\.(\d+)\.(\d+)\b", out)
        if m:
            return (int(m.group(1)), int(m.group(2)), int(m.group(3)))
        return None
    except Exception:
        return None


class CrispASR(BaseASR):
    """CrispASR 本地转录后端（多后端 ASR 引擎）。

    CrispASR 是 whisper.cpp 的兼容分支，支持多种识别后端（whisper / parakeet /
    funasr / sensevoice / voxtral 等），输出标准 SRT 字幕。

    - 后端通过 ``--backend <name>`` 选择；
    - 模型通过 ``-m <auto|filename>`` 选择，缺失模型通过 ``--auto-download`` 下载；
    - VAD 通过 ``--vad -vm <method>`` 选择；
    - 默认启用 GPU，可通过 ``--no-gpu`` 关闭。

    用法示例:
        crispasr.exe --backend parakeet -m auto -f <audio.wav> -l <lang> \
            -osrt -of <base> --vad -vm silero
    """

    def __init__(
        self,
        audio_path,
        language="en",
        crisp_asr_path=None,
        backend="whisper",
        model="auto",
        vad_method="silero",
        lid_method=None,
        use_gpu: bool = True,
        use_vad: bool = True,
        use_cache: bool = False,
        need_word_time_stamp: bool = False,
        license_acceptances: tuple[str, ...] = (),
        engine_flavor: str = "auto",
        alignment_mode: str = "default",
        aligner: str = "qwen3-forced-aligner",
        word_timestamps: bool = False,
        separation_backend: str = "none",
        hotwords: str = "",
        hotwords_boost: float = 0.0,
        transcript_mode: str = "verbatim",
        no_speaker_labels: bool = False,
        frequency_penalty: float = 0.0,
        chunk_seconds: int = 0,
        jav_mode: bool = False,
        jav_filter_vocalisations: bool = True,
    ):
        super().__init__(audio_path, False)
        assert os.path.exists(audio_path), f"音频文件 {audio_path} 不存在"
        assert audio_path.endswith(".wav"), f"音频文件 {audio_path} 必须是WAV格式"

        self.backend = backend or "whisper"
        self.vad_method = vad_method or "silero"
        if separation_backend not in SEPARATION_BACKENDS:
            raise ValueError(f"未知人声分离后端: {separation_backend}")
        self.separation_backend = separation_backend
        if transcript_mode not in TRANSCRIPT_MODES:
            raise ValueError(f"未知转录风格: {transcript_mode}")
        self.transcript_mode = transcript_mode
        # Enforce consent outside the GUI too, before downloads or inference.
        self.accepted_license = accepted_license_tag(
            self.backend, model or "auto", license_acceptances
        )
        self.separation_accepted_license = (
            accepted_license_tag(self.separation_backend, "auto", license_acceptances)
            if self.separation_backend != "none"
            else None
        )

        # Only use exact local matches. A missing selected model must never
        # silently turn into "auto" or a different quantization/architecture.
        self.model_arg = model or "auto"
        self.hf_repo = None
        if self.model_arg in CRISP_ASR_HF_REPOS:
            candidate = Path(MODEL_PATH) / self.model_arg
            if candidate.is_file():
                self.model_arg = str(candidate)
            else:
                self.hf_repo = CRISP_ASR_HF_REPOS[self.model_arg]
        elif self.backend == "whisper" and self.model_arg not in ("auto", "default"):
            if not Path(self.model_arg).is_file():
                raise ValueError(f"找不到指定 Whisper 模型: {self.model_arg}，不会改用其他模型")
        logger.info("使用模型: backend=%s, model=%s", self.backend, self.model_arg)

        # 定位 crispasr 可执行文件（缺失时在 _run 阶段自动下载，不在此处抛错）
        self.crisp_asr_path = Path(crisp_asr_path) if crisp_asr_path else CRISP_ASR_BIN

        self.language = language
        self.lid_method = lid_method
        if engine_flavor not in ENGINE_FLAVORS:
            raise ValueError(f"未知引擎版本: {engine_flavor}")
        self.engine_flavor = engine_flavor
        # Explicit CPU flavors always disable offload; the GPU switch also
        # allows CPU execution with a GPU build.
        self.use_gpu = use_gpu and engine_flavor not in ("cpu", "cpu-legacy")
        self.use_vad = use_vad
        self.word_timestamps = bool(word_timestamps)
        self.need_word_time_stamp = need_word_time_stamp or self.word_timestamps
        self.alignment_mode = alignment_mode
        self.aligner = aligner
        self.hotwords = (hotwords or "").strip()
        self.hotwords_boost = float(hotwords_boost or 0.0)
        self.no_speaker_labels = bool(no_speaker_labels)
        self.frequency_penalty = float(frequency_penalty or 0.0)
        self.chunk_seconds = int(chunk_seconds or 0)
        self.jav_mode = bool(jav_mode)
        self.jav_filter_vocalisations = bool(jav_filter_vocalisations)
        if self.jav_mode:
            self.language = "ja"
            self.word_timestamps = False
            self.need_word_time_stamp = False
            self.alignment_mode = "native"
            self.frequency_penalty = max(self.frequency_penalty, 0.2)
        self._alignment_args = alignment_args(
            self.alignment_mode, self.aligner, self.language, self.word_timestamps
        )
        self._custom_engine = crisp_asr_path is not None
        self.process = None

    def _ensure_engine(self, callback) -> None:
        """Keep each managed flavor in its own directory, safe for queued jobs."""
        from app.thread.crisp_asr_download_thread import validate_engine

        flavor = self.engine_flavor
        if not self.use_gpu:
            # Qwen alignment creates its own GPU-enabled context upstream.
            # Use a CPU-only binary, not just the main ASR's --no-gpu flag.
            flavor = "cpu-legacy" if flavor == "cpu-legacy" else "cpu"
        elif flavor == "auto":
            flavor = "cuda" if self.use_gpu and cuda_available() else "cpu"
        if self._custom_engine:
            validate_engine(self.crisp_asr_path, flavor)
            return
        # Reuse the original bundled CUDA12 build in Auto mode without moving it.
        if self.engine_flavor == "auto" and CRISP_ASR_BIN.is_file():
            try:
                validate_engine(CRISP_ASR_BIN, flavor)
                self.crisp_asr_path = CRISP_ASR_BIN
                return
            except (RuntimeError, OSError, subprocess.SubprocessError):
                pass
        self.crisp_asr_path = CRISP_ASR_BIN.parent / flavor / "crispasr.exe"
        self._download_engine(callback, flavor=flavor)

    def _download_engine(self, callback, prefer_gpu: bool = False, flavor=None):
        """下载并安装 CrispASR 引擎（CPU 或 CUDA 构建）。"""
        try:
            from app.thread.crisp_asr_download_thread import (
                download_crisp_asr_engine_sync,
            )
        except Exception as e:  # pragma: no cover
            raise FileNotFoundError(
                f"未找到 CrispASR 引擎，且无法加载下载模块: {e}"
            )

        target_dir = self.crisp_asr_path.parent

        def _dl_progress(pct: int, msg: str):
            # 引擎下载占进度前 30%，避免与转录进度冲突
            callback(min(int(pct * 0.3), 30), msg)

        exe = download_crisp_asr_engine_sync(
            target_dir,
            prefer_gpu=prefer_gpu,
            progress=_dl_progress,
            force=False,  # 验证并复用同版本；批次任务不会重复覆盖正在使用的引擎。
            flavor=flavor,
        )
        self.crisp_asr_path = Path(exe)
        logger.info("CrispASR 引擎已就绪: %s (GPU=%s)", self.crisp_asr_path, prefer_gpu)
        callback(30, "引擎就绪，开始转录…")

    def _make_segments(self, resp_data: str) -> list[ASRDataSeg]:
        asr_data = ASRData.from_srt(resp_data)
        # 仅过滤纯音乐/音效标记整行，避免误删 "(Speaker 1) ..." / "[S01] ..." 等带说话人前缀的对白
        pure_tag_re = re.compile(
            r"^(?:\[[^\]]+\]|\([^)]+\)|【[^】]+】|（[^）]+）)$"
        )
        filtered_segments = []
        for seg in asr_data.segments:
            text = seg.text.strip()
            if not pure_tag_re.match(text):
                filtered_segments.append(seg)
        return filtered_segments

    def _build_command(self, wav_path: Path, output_base: Path) -> list[str]:
        """构建 crispasr 命令行参数。

        Args:
            wav_path: 输入 WAV 文件路径
            output_base: 输出文件基础路径（不含扩展名，CrispASR 会追加 .srt）
        """
        params = [
            str(self.crisp_asr_path),
            "--backend",
            self.backend,
            "-m",
            str(self.model_arg),
            "--auto-download",
            "-f",
            str(wav_path),
            "-l",
            self.language,
            "--output-srt",
            "--output-file",
            str(output_base),
        ]

        if self.hf_repo:
            params.extend(["--hf-repo", self.hf_repo, "--hf-file", self.model_arg])
        if self.accepted_license:
            params.extend(["--accept-license", self.accepted_license])
        params.extend(self._alignment_args)

        # GPU 控制：默认启用 GPU，关闭时传 --no-gpu
        if not self.use_gpu:
            params.append("--no-gpu")

        # VAD 分段（更适合字幕场景），并指定 VAD 方法
        if self.use_vad:
            params.append("--vad")
            if self.vad_method and self.vad_method != "silero":
                params.extend(["--vad-model", self.vad_method])

        # 语种自动检测：对没有原生 LID capability 的后端，CrispASR 靠额外的
        # audio-LID 预处理模型实现 "-l auto"，
        # 通过 --lid-backend 指定该预处理模型（默认 FireRed，见 crisp_asr_catalog）。
        # 对有原生 LID 能力的后端，"-l auto" 本身已足够，不需要也不应传该参数。
        if self.language == "auto" and self.lid_method:
            params.extend(["--lid-backend", self.lid_method])

        # 中文模式下添加提示语（whisper 后端支持 --prompt）
        if self.language == "zh" and self.backend == "whisper":
            params.extend(
                ["--prompt", "你好，我们需要使用简体中文，以下是普通话的句子。"]
            )

        # 热词增强 / 上下文提示（v0.8.61）
        if self.hotwords:
            if self.backend in ("qwen3", "qwen3-1.7b", "vibevoice"):
                params.extend(["--context", self.hotwords])
            else:
                params.extend(["--hotwords", self.hotwords])
                if self.hotwords_boost > 0:
                    params.extend(["--hotwords-boost", f"{self.hotwords_boost:g}"])

        # Cohere Transcribe 2 转录风格（verbatim 默认不传）
        if self.backend == "cohere_v2" and self.transcript_mode != "verbatim":
            params.extend(["--transcript-mode", self.transcript_mode])

        # 隐藏说话人标签（JAV 模式需保留 ASR 原始说话人标签用于双人合并与喘息判定，后处理再移除）
        if self.no_speaker_labels and not self.jav_mode:
            params.append("--no-speaker-labels")

        # 防重复惩罚
        if self.frequency_penalty > 0:
            params.extend(["--frequency-penalty", f"{self.frequency_penalty:g}"])

        # 无 VAD 时的回退分块时长
        if self.chunk_seconds > 0:
            params.extend(["--chunk-seconds", str(int(self.chunk_seconds))])

        return params

    def _build_separation_command(self, wav_path: Path, sep_out_dir: Path) -> list[str]:
        """构建人声分离 / 降噪预处理命令行参数（--separate）。"""
        params = [
            str(self.crisp_asr_path),
            "--separate",
            "--backend",
            self.separation_backend,
            "-m",
            "auto",
            "--auto-download",
            "-f",
            str(wav_path),
            "--sep-output-dir",
            str(sep_out_dir),
        ]
        stem = SEPARATION_STEMS.get(self.separation_backend, "all")
        if stem and stem != "all":
            params.extend(["--stems", stem])
        if not self.use_gpu:
            params.append("--no-gpu")
        if self.separation_accepted_license:
            params.extend(["--accept-license", self.separation_accepted_license])
        return params

    def _separate_audio(self, wav_path: Path, work_dir: Path, callback) -> list[Path]:
        """执行 CrispASR 人声分离预处理，返回重采样为 16kHz 单声道的 WAV 轨道列表。"""
        sep_out = work_dir / "separated"
        sep_out.mkdir(parents=True, exist_ok=True)
        callback(5, f"正在执行人声分离 ({self.separation_backend})…")
        params = self._build_separation_command(wav_path, sep_out)
        logger.info("人声分离命令: %s", " ".join(params))
        result = subprocess.run(
            params,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        if result.returncode != 0:
            tail = (result.stderr or result.stdout or "")[-500:]
            raise RuntimeError(
                f"人声分离失败 ({self.separation_backend}, code {result.returncode}): {tail}"
            )
        stem = SEPARATION_STEMS.get(self.separation_backend, "all")
        if stem and stem != "all":
            candidates = sorted(sep_out.glob(f"*_{stem}.wav"))
        else:
            candidates = sorted(sep_out.glob("*.wav"))
        if not candidates:
            candidates = sorted(sep_out.glob("*.wav"))
        if not candidates:
            raise RuntimeError(f"人声分离未生成输出 WAV 文件: {sep_out}")

        resampled: list[Path] = []
        for idx, track in enumerate(candidates):
            out_16k = work_dir / f"sep_16k_{idx:02d}.wav"
            ff_cmd = [
                "ffmpeg",
                "-i",
                str(track),
                "-ac",
                "1",
                "-ar",
                "16000",
                "-af",
                "aresample=async=1",
                "-rf64",
                "auto",
                "-y",
                str(out_16k),
            ]
            ff = subprocess.run(
                ff_cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            if ff.returncode != 0 or not out_16k.is_file():
                raise RuntimeError(f"分离音轨重采样失败: {ff.stderr[-500:]}")
            resampled.append(out_16k)
        return resampled

    def _run(self, callback=None) -> str:
        if callback is None:
            callback = lambda x, y: None

        # 确保引擎可用：缺失/版本过低则自动下载升级（模型由 CrispASR 按需下载）
        self._ensure_engine(callback)

        total_duration = self.get_audio_duration(self.audio_path) or 600
        logger.info("音频总时长: %d 秒", total_duration)

        if self.separation_backend != "none":
            temp_root = Path(tempfile.gettempdir()) / "bk_asr"
            temp_root.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=temp_root) as temp_path:
                tracks = self._separate_audio(
                    Path(self.audio_path), Path(temp_path), callback
                )
                if len(tracks) == 1:
                    track_path = str(tracks[0])
                    if total_duration > CRISPASR_MAX_SINGLE_RUN_SECONDS:
                        orig = self.audio_path
                        try:
                            self.audio_path = track_path
                            return self._run_split_on_silence(total_duration, callback)
                        finally:
                            self.audio_path = orig
                    return self._transcribe_wav_to_srt(track_path, total_duration, callback)
                # 多说话人独立音轨（如 MT-Sidon）：逐轨转录并按时间轴合并
                all_segments: list[ASRDataSeg] = []
                n_tracks = len(tracks)
                for idx, track in enumerate(tracks, 1):
                    base_pct = int((idx - 1) / n_tracks * 100)
                    span = max(1, int(100 / n_tracks))

                    def _track_cb(p, msg, _base=base_pct, _span=span, _idx=idx):
                        callback(
                            min(98, _base + int(p * _span / 100)),
                            f"[speaker {_idx}/{n_tracks}] {msg}",
                        )

                    seg_srt = self._transcribe_wav_to_srt(
                        str(track), total_duration, _track_cb
                    )
                    seg_data = ASRData.from_srt(seg_srt)
                    for s in seg_data.segments:
                        text = s.text.strip()
                        if not self.no_speaker_labels and text:
                            text = f"(speaker {idx}) {text}"
                        all_segments.append(
                            ASRDataSeg(
                                text,
                                s.start_time,
                                s.end_time,
                                getattr(s, "translated_text", "") or "",
                            )
                        )
                all_segments.sort(key=lambda seg: (seg.start_time, seg.end_time))
                callback(100, "转换完成")
                return ASRData(all_segments).to_srt()

        # 超过引擎 32 位采样点上限（~37.28h）的超长音频：按静音点切分后逐段转录。
        if total_duration > CRISPASR_MAX_SINGLE_RUN_SECONDS:
            logger.warning(
                "音频时长 %ds 超过 CrispASR 引擎单次上限 %ds，改用按静音切分的分段转录。",
                total_duration,
                CRISPASR_MAX_SINGLE_RUN_SECONDS,
            )
            return self._run_split_on_silence(total_duration, callback)

        return self._transcribe_wav_to_srt(self.audio_path, total_duration, callback)

    def _transcribe_wav_to_srt(self, audio_path, total_duration: int, callback) -> str:
        """对单个 WAV 文件执行一次 crispasr 转录，返回 SRT 文本。

        Args:
            audio_path: 输入 WAV 路径（需为 16k 单声道 WAV）
            total_duration: 该音频总时长（秒），用于进度换算
            callback: 进度回调 callback(progress:int, msg:str)
        """
        total_duration = max(1, int(total_duration))

        temp_root = Path(tempfile.gettempdir()) / "bk_asr"
        temp_root.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(dir=temp_root) as temp_path:
            temp_dir = Path(temp_path)
            wav_path = temp_dir / "audio.wav"
            output_base = temp_dir / "audio"
            output_srt = output_base.with_suffix(".srt")

            try:
                shutil.copy2(audio_path, wav_path)

                params = self._build_command(wav_path, output_base)
                logger.info("完整命令行参数: %s", " ".join(params))

                self.process = subprocess.Popen(
                    params,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=(
                        subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
                    ),
                )

                full_output = []
                while True:
                    try:
                        line = self.process.stdout.readline()
                    except Exception:
                        break
                    if not line:
                        if self.process.poll() is not None:
                            break
                        continue

                    full_output.append(line)

                    # 实时输出 CrispASR 日志（去掉行尾换行）
                    stripped = line.rstrip("\r\n")
                    if stripped:
                        logger.info("[CrispASR] %s", stripped)

                    # 解析进度（whisper.cpp 兼容输出: [HH:MM:SS.mmm --> ...]）
                    if " --> " in line and "[" in line:
                        try:
                            time_str = line.split("[")[1].split(" -->")[0].strip()
                            current_time = sum(
                                float(x) * y
                                for x, y in zip(
                                    reversed(time_str.split(":")), [1, 60, 3600]
                                )
                            )
                            progress = int(min(current_time / total_duration * 100, 98))
                            callback(progress, f"{progress}% 正在转换")
                        except (ValueError, IndexError):
                            continue

                self.process.wait()

                if self.process.returncode != 0:
                    code = self.process.returncode
                    if code == 31 and any(
                        "keeping ASR timestamps" in ln for ln in full_output
                    ):
                        recovered = self._recover_srt_from_stdout(full_output)
                        if recovered:
                            logger.warning(
                                "部分片段对齐回退到原始时间戳 (code 31)，已从标准输出恢复字幕"
                            )
                            callback(100, "转换完成")
                            return recovered
                    # 0xFFFFFFFF / -1 等通常为后端崩溃（如长音频 + 实验性后端不稳定）
                    hint = ""
                    if code in (4294967295, -1, 3221225477, -1073741819):
                        hint = (
                            "（该后端在当前音频上崩溃，建议改用更稳定的后端"
                            "如 SenseVoice / Paraformer-zh / Whisper，"
                            "或将 VAD 方法改为 Silero）"
                        )
                    raise RuntimeError(
                        f"CrispASR 执行失败 (code {code}){hint}: "
                        + "".join(full_output[-20:])
                    )

                callback(100, "转换完成")

                if not output_srt.exists():
                    raise RuntimeError(f"输出文件未生成: {output_srt}")

                # 某些后端在长音频上可能输出被截断的多字节字符，导致严格 UTF-8 解码失败。
                # 使用 errors="replace" 容错读取，避免整个转录结果因个别坏字节而丢失。
                return output_srt.read_text(encoding="utf-8", errors="replace")

            except Exception as e:
                logger.exception("CrispASR 处理失败")
                raise RuntimeError(f"生成 SRT 文件失败: {str(e)}")

    # ---- 超长音频：按静音点切分 → 分段转录 → 时间轴拼接 ----

    def _run_split_on_silence(self, total_duration: int, callback) -> str:
        """对超过引擎单次上限的超长音频，按静音点切分为若干段分别转录后拼接。

        - 切点由 ffmpeg ``silencedetect`` 在目标位置附近寻找静音区间，保证不会在
          语句中间切割（无断句质量损失）；
        - 每段落在引擎的 32 位采样点上限之内；
        - 各段 SRT 的时间戳按该段在原音频中的起始偏移平移后合并重排。
        """
        # 每段目标时长：取上限的 90%，为寻找静音切点留出浮动空间。
        segment_target = int(CRISPASR_MAX_SINGLE_RUN_SECONDS * 0.9)
        boundaries = self._find_silence_split_points(total_duration, segment_target)
        # 组装 [(start, end), ...] 段区间
        cut_points = [0.0] + boundaries + [float(total_duration)]
        segments = [
            (cut_points[i], cut_points[i + 1]) for i in range(len(cut_points) - 1)
        ]
        segments = [(s, e) for (s, e) in segments if e - s > 0.5]
        n_seg = len(segments)
        logger.info("超长音频将切分为 %d 段进行转录", n_seg)

        temp_root = Path(tempfile.gettempdir()) / "bk_asr"
        temp_root.mkdir(parents=True, exist_ok=True)

        all_segments: list[ASRDataSeg] = []
        with tempfile.TemporaryDirectory(dir=temp_root) as temp_path:
            temp_dir = Path(temp_path)
            for idx, (start, end) in enumerate(segments):
                seg_dur = end - start
                seg_wav = temp_dir / f"seg_{idx:03d}.wav"
                # 从原音频裁剪出该段，输出 16k 单声道 WAV（RF64 自动，规避 4GiB 上限）
                self._extract_segment(self.audio_path, start, seg_dur, seg_wav)

                base_pct = int(idx / n_seg * 100)

                def _seg_cb(p, msg, _base=base_pct, _span=int(100 / n_seg)):
                    callback(min(98, _base + int(p * _span / 100)),
                             f"[{idx + 1}/{n_seg}] {msg}")

                _seg_cb(0, "分段转录中")
                seg_srt = self._transcribe_wav_to_srt(
                    str(seg_wav), int(seg_dur) or 1, _seg_cb
                )

                # 将该段字幕时间轴平移 start(ms) 后并入总结果
                offset_ms = int(start * 1000)
                seg_data = ASRData.from_srt(seg_srt)
                for s in seg_data.segments:
                    all_segments.append(
                        ASRDataSeg(
                            s.text,
                            s.start_time + offset_ms,
                            s.end_time + offset_ms,
                            getattr(s, "translated_text", "") or "",
                        )
                    )

                # 段转录完成后删除临时 WAV，避免超长音频的多段切片同时占用磁盘
                try:
                    seg_wav.unlink(missing_ok=True)
                except Exception:
                    pass

        callback(100, "转换完成")
        merged = ASRData(all_segments)
        return merged.to_srt()

    def _find_silence_split_points(
        self, total_duration: int, segment_target: int
    ) -> list[float]:
        """用 ffmpeg silencedetect 找到接近各目标切点的静音中点，返回切点时间(秒)列表。

        若某目标点附近找不到静音，则回退为该目标点本身（极少见；此时仅该点可能
        有一次断句，不影响其余切点）。
        """
        if total_duration <= segment_target:
            return []

        # 需要的切点数量
        n_cuts = int((total_duration - 1) // segment_target)
        targets = [segment_target * (i + 1) for i in range(n_cuts)]

        silences = self._detect_silences(self.audio_path)

        split_points: list[float] = []
        for t in targets:
            best = None
            best_dist = None
            for (s_start, s_end) in silences:
                mid = (s_start + s_end) / 2.0
                # 只在目标点前后一段窗口内找（窗口 = 目标段长的 20%）
                if abs(mid - t) > segment_target * 0.2:
                    continue
                d = abs(mid - t)
                if best_dist is None or d < best_dist:
                    best_dist = d
                    best = mid
            split_points.append(best if best is not None else float(t))
        # 去重并保证递增
        uniq: list[float] = []
        for p in split_points:
            if not uniq or p > uniq[-1] + 0.5:
                uniq.append(p)
        return uniq

    def _detect_silences(self, audio_path) -> list[tuple]:
        """运行 ffmpeg silencedetect，返回静音区间列表 [(start_s, end_s), ...]。"""
        cmd = [
            "ffmpeg",
            "-i",
            str(audio_path),
            "-af",
            "silencedetect=noise=-30dB:d=0.5",
            "-f",
            "null",
            "-",
        ]
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        except Exception as e:
            logger.warning("silencedetect 执行失败，将按固定时间点切分: %s", e)
            return []

        info = result.stderr or ""
        starts = [float(m) for m in re.findall(r"silence_start:\s*([\d.]+)", info)]
        ends = [float(m) for m in re.findall(r"silence_end:\s*([\d.]+)", info)]
        pairs = []
        for i, s in enumerate(starts):
            e = ends[i] if i < len(ends) else s + 0.5
            pairs.append((s, e))
        logger.info("检测到 %d 段静音", len(pairs))
        return pairs

    def _extract_segment(self, src, start_s: float, dur_s: float, out_wav) -> None:
        """从源音频裁剪 [start_s, start_s+dur_s) 段，输出 16k 单声道 WAV（RF64 自动）。"""
        cmd = [
            "ffmpeg",
            "-ss",
            f"{start_s:.3f}",
            "-i",
            str(src),
            "-t",
            f"{dur_s:.3f}",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-af",
            "aresample=async=1",
            "-rf64",
            "auto",
            "-y",
            str(out_wav),
        ]
        logger.info("裁剪分段音频: %s", " ".join(cmd))
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        if result.returncode != 0 or not Path(out_wav).is_file():
            raise RuntimeError(f"分段音频裁剪失败: {result.stderr[-500:]}")

    def _recover_srt_from_stdout(self, lines: list[str]) -> str | None:
        """当部分切片因对齐异常回退到 ASR 段级时间戳导致严格检查退出 (code 31) 时，从标准输出恢复字幕。"""
        ts_re = re.compile(
            r"^\[(\d{2}):(\d{2}):(\d{2})\.(\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})\.(\d{3})\]\s*(.+)$"
        )
        segments: list[ASRDataSeg] = []
        for raw in lines:
            m = ts_re.match(raw.strip())
            if not m:
                continue
            h1, m1, s1, ms1, h2, m2, s2, ms2, text = m.groups()
            start_ms = ((int(h1) * 3600 + int(m1) * 60 + int(s1)) * 1000) + int(ms1)
            end_ms = ((int(h2) * 3600 + int(m2) * 60 + int(s2)) * 1000) + int(ms2)
            seg = ASRDataSeg(text.strip(), start_ms, end_ms)
            if self.word_timestamps and len(seg.text) > 2 and not (
                len(seg.text.split()) == 1 and seg.text.isascii()
            ):
                segments.extend(ASRData([seg]).split_to_word_segments().segments)
            else:
                segments.append(seg)
        if not segments:
            return None
        return ASRData(segments).to_srt()

    def _get_key(self):
        return (
            f"crispasr-{self.crc32_hex}-{self.word_timestamps}"
            f"-{self.backend}-{Path(str(self.model_arg)).name}-{self.language}"
            f"-{self.alignment_mode}-{self.aligner}-{self.engine_flavor}-{self.use_gpu}"
            f"-{self.separation_backend}-{self.transcript_mode}-{self.no_speaker_labels}"
            f"-{self.hotwords}-{self.hotwords_boost:g}-{self.frequency_penalty:g}-{self.chunk_seconds}"
            f"-jav{int(self.jav_mode)}-fv{int(self.jav_filter_vocalisations)}"
        )

    def get_audio_duration(self, filepath: str) -> int:
        try:
            cmd = ["ffmpeg", "-i", filepath]
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            info = result.stderr
            if duration_match := re.search(r"Duration: (\d+):(\d+):(\d+\.\d+)", info):
                hours, minutes, seconds = map(float, duration_match.groups())
                return int(hours * 3600 + minutes * 60 + seconds)
            return 600
        except Exception as e:
            logger.exception("获取音频时长时出错: %s", str(e))
            return 600
