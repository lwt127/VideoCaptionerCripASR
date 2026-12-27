"""BaseASR adapter running MOSS-Transcribe-Diarize-JA-NSFW (BF16 + mmproj) via GGML.

Adapted from jaykwok/jav-sub (Apache License 2.0, Copyright 2026 Jay).
"""

from __future__ import annotations

import os
import re
import tempfile
import wave
from pathlib import Path

import numpy as np

from app.config import MODEL_PATH
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.bk_asr.base import BaseASR
from app.core.utils.logger import setup_logger

from .chunking import analyze_wav_energy, plan_chunk_cuts_detailed
from .moss_spec import (
    build_moss_prompt,
    compute_moss_max_new_tokens,
    normalize_japanese_text,
    parse_moss_transcript,
)
from .runtime_assets import ensure_moss_ja_nsfw_assets
from .worker import SubprocessMossEngine

logger = setup_logger("moss_ja_nsfw")

_SPK_NUM_RE = re.compile(r"(\d+)")


def _format_speaker_prefix(raw_speaker: str) -> str:
    m = _SPK_NUM_RE.search(str(raw_speaker or ""))
    if not m:
        return ""
    return f"(Speaker {int(m.group(1))}) "


def _load_wav_slice_f32(wav_path: Path, start_s: float, end_s: float) -> np.ndarray:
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
    samples = np.frombuffer(raw, dtype=np.int16)
    if n_channels > 1:
        samples = samples.reshape(-1, n_channels)[:, 0]
    return samples.astype(np.float32) / 32768.0


class MossJaNsfwASR(BaseASR):
    """MOSS-Transcribe-Diarize-JA-NSFW (BF16 + mmproj) GPU ASR backend."""

    def __init__(
        self,
        audio_path: str,
        hotwords: str = "",
        use_gpu: bool = True,
        use_cache: bool = False,
        engine_flavor: str = "auto",
        separation_backend: str = "none",
        license_acceptances: tuple[str, ...] = (),
        no_speaker_labels: bool = False,
        jav_mode: bool = True,
        jav_filter_vocalisations: bool = True,
        need_word_time_stamp: bool = False,
    ):
        super().__init__(audio_path, use_cache=use_cache)
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"音频文件 {audio_path} 不存在")
        if not audio_path.lower().endswith(".wav"):
            raise ValueError(f"音频文件 {audio_path} 必须是 WAV 格式")
        if not use_gpu or engine_flavor in ("cpu", "cpu-legacy"):
            raise RuntimeError(
                "MOSS-Transcribe-Diarize-JA-NSFW 需要 GPU（CUDA / Vulkan）运行，请开启 GPU 加速。"
            )
        self.hotwords = (hotwords or "").strip()
        self.use_gpu = bool(use_gpu)
        self.engine_flavor = engine_flavor or "auto"
        self.separation_backend = separation_backend or "none"
        self.license_acceptances = tuple(license_acceptances or ())
        self.no_speaker_labels = bool(no_speaker_labels)
        self.jav_mode = bool(jav_mode)
        self.jav_filter_vocalisations = bool(jav_filter_vocalisations)

    def _make_segments(self, resp_data: str) -> list[ASRDataSeg]:
        return ASRData.from_srt(resp_data).segments

    def _get_key(self) -> str:
        return (
            f"moss-ja-nsfw-{self.crc32_hex}-{self.hotwords}"
            f"-{self.separation_backend}-{self.no_speaker_labels}"
            f"-jav{int(self.jav_mode)}-fv{int(self.jav_filter_vocalisations)}"
        )

    def _transcribe_span(
        self,
        engine,
        wav_path: Path,
        start_s: float,
        end_s: float,
        prompt: str,
        *,
        depth: int = 0,
        speaker_override: str = "",
    ) -> list[ASRDataSeg]:
        dur_s = max(0.1, end_s - start_s)
        max_tok = compute_moss_max_new_tokens(dur_s)
        if isinstance(engine, SubprocessMossEngine):
            out = engine.transcribe_span(
                wav_path, start_s, end_s, prompt, max_new_tokens=max_tok
            )
            if not out.text and not out.loop_detected and not out.truncated_at_cap:
                return []
        else:
            audio_f32 = _load_wav_slice_f32(wav_path, start_s, end_s)
            if audio_f32.size == 0:
                return []
            out = engine.transcribe(audio_f32, prompt, max_new_tokens=max_tok)
        if (out.loop_detected or out.truncated_at_cap) and dur_s > 25.0 and depth < 2:
            mid = 0.5 * (start_s + end_s)
            logger.warning(
                "MOSS chunk %.1f–%.1fs loop/truncated; splitting at %.1fs",
                start_s,
                end_s,
                mid,
            )
            return self._transcribe_span(
                engine, wav_path, start_s, mid, prompt, depth=depth + 1, speaker_override=speaker_override
            ) + self._transcribe_span(
                engine, wav_path, mid, end_s, prompt, depth=depth + 1, speaker_override=speaker_override
            )

        parsed = parse_moss_transcript(out.text, duration_s=dur_s)
        segments: list[ASRDataSeg] = []
        keep_prefix = self.jav_mode or (not self.no_speaker_labels)
        for seg in parsed:
            text = normalize_japanese_text(str(seg.get("text") or ""))
            if not text:
                continue
            s0 = max(start_s, start_s + float(seg.get("start", 0.0)))
            s1 = max(s0 + 0.05, min(end_s + 0.5, start_s + float(seg.get("end", dur_s))))
            if keep_prefix:
                spk = speaker_override or str(seg.get("speaker") or "")
                prefix = _format_speaker_prefix(spk)
                if prefix:
                    text = f"{prefix}{text}"
            segments.append(
                ASRDataSeg(text, int(round(s0 * 1000)), int(round(s1 * 1000)))
            )
        return segments

    def _run_on_wav(self, wav_path: Path, engine, prompt: str, callback, speaker_override: str = "") -> list[ASRDataSeg]:
        profile = analyze_wav_energy(wav_path)
        spans = plan_chunk_cuts_detailed(
            profile.pause_runs,
            profile.duration_s,
            max_s=180.0,
            min_s=30.0,
            rms=profile.rms,
            frame_s=profile.frame_s,
        )
        if not spans:
            return []
        all_segs: list[ASRDataSeg] = []
        n = len(spans)
        for idx, sp in enumerate(spans):
            pct = 30 + int((idx / n) * 65)
            callback(pct, f"MOSS-JA-NSFW 转录中 [{idx + 1}/{n}]")
            all_segs.extend(
                self._transcribe_span(
                    engine, wav_path, sp.start_s, sp.end_s, prompt, speaker_override=speaker_override
                )
            )
        return all_segs

    def _run(self, callback=None) -> str:
        if callback is None:
            callback = lambda _p, _m: None

        use_vulkan = self.engine_flavor == "vulkan"
        runtime_dir, model_path, mmproj_path = ensure_moss_ja_nsfw_assets(
            Path(MODEL_PATH), use_vulkan=use_vulkan, callback=callback
        )
        logger.info(
            "MOSS-JA-NSFW assets: runtime=%s model=%s mmproj=%s",
            runtime_dir,
            model_path,
            mmproj_path,
        )
        prompt = build_moss_prompt(hotwords=self.hotwords)

        def _execute(tracks: list[tuple[Path, str]]) -> str:
            callback(28, "正在加载 MOSS-Transcribe-Diarize-JA-NSFW 到 GPU…")
            engine = SubprocessMossEngine(
                runtime_dir=runtime_dir,
                model_path=model_path,
                mmproj_path=mmproj_path,
                allow_non_amd_vulkan=use_vulkan,
            )
            try:
                all_segs: list[ASRDataSeg] = []
                for wav_p, spk in tracks:
                    all_segs.extend(
                        self._run_on_wav(wav_p, engine, prompt, callback, speaker_override=spk)
                    )
                all_segs.sort(key=lambda s: (s.start_time, s.end_time))
                callback(100, "转换完成")
                return ASRData(all_segs).to_srt()
            finally:
                engine.close()

        if self.separation_backend != "none":
            from app.core.bk_asr.crisp_asr import CrispASR

            temp_root = Path(tempfile.gettempdir()) / "bk_asr"
            temp_root.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=temp_root) as temp_dir:
                sep_helper = CrispASR(
                    self.audio_path,
                    language="ja",
                    use_gpu=self.use_gpu,
                    engine_flavor=self.engine_flavor,
                    separation_backend=self.separation_backend,
                    license_acceptances=self.license_acceptances,
                )
                sep_helper._ensure_engine(callback)
                wav_tracks = sep_helper._separate_audio(
                    Path(self.audio_path), Path(temp_dir), callback
                )
                tracks = (
                    [(wav_tracks[0], "")]
                    if len(wav_tracks) == 1
                    else [(p, f"Speaker {i}") for i, p in enumerate(wav_tracks, 1)]
                )
                return _execute(tracks)

        return _execute([(Path(self.audio_path), "")])
