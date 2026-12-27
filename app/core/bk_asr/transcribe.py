from typing import Optional

from app.core.bk_asr.bcut import BcutASR
from app.core.bk_asr.crisp_asr import CrispASR
from app.core.bk_asr.faster_whisper import FasterWhisperASR
from app.core.bk_asr.jianying import JianYingASR
from app.core.bk_asr.kuaishou import KuaiShouASR
from app.core.bk_asr.whisper_api import WhisperAPI
from app.core.bk_asr.whisper_cpp import WhisperCppASR
from app.core.bk_asr.asr_data import ASRData
from app.core.entities import TranscribeConfig, TranscribeModelEnum


def transcribe(audio_path: str, config: TranscribeConfig, callback=None) -> ASRData:
    """
    使用指定的转录配置对音频文件进行转录

    Args:
        audio_path: 音频文件路径
        config: 转录配置
        callback: 进度回调函数,接收两个参数(progress: int, message: str)

    Returns:
        ASRData: 转录结果数据
    """
    if callback is None:
        callback = lambda x, y: None

    # 获取ASR模型类
    ASR_MODELS = {
        TranscribeModelEnum.JIANYING: JianYingASR,
        # TranscribeModelEnum.KUAISHOU: KuaiShouASR,
        TranscribeModelEnum.BIJIAN: BcutASR,
        TranscribeModelEnum.WHISPER_CPP: WhisperCppASR,
        TranscribeModelEnum.CRISP_ASR: CrispASR,
        TranscribeModelEnum.WHISPER_API: WhisperAPI,
        TranscribeModelEnum.FASTER_WHISPER: FasterWhisperASR,
    }

    asr_class = ASR_MODELS.get(config.transcribe_model)
    if not asr_class:
        raise ValueError(f"无效的转录模型: {config.transcribe_model}")

    # 构建ASR参数
    asr_args = {
        "use_cache": config.use_asr_cache,
        "need_word_time_stamp": config.need_word_time_stamp,
    }

    # 根据不同模型添加特定参数
    if config.transcribe_model == TranscribeModelEnum.WHISPER_CPP:
        asr_args.update(
            {
                "language": config.transcribe_language,
                "whisper_model": config.whisper_model,
            }
        )
    elif config.transcribe_model == TranscribeModelEnum.CRISP_ASR:
        from app.core.bk_asr.crisp_asr_catalog import (
            needs_lid_pre_step,
            resolve_lid_method,
            resolve_model,
            resolve_vad_method,
        )

        backend, model = resolve_model(
            config.crisp_asr_backend or "", config.crisp_asr_model or ""
        )
        if backend == "moss-ja-nsfw":
            from app.core.bk_asr.moss_ja_nsfw import MossJaNsfwASR

            asr_class = MossJaNsfwASR
            asr_args.update(
                {
                    "hotwords": config.crisp_asr_hotwords,
                    "use_gpu": config.crisp_asr_use_gpu,
                    "engine_flavor": config.crisp_asr_engine_flavor,
                    "separation_backend": config.crisp_asr_separation_backend,
                    "license_acceptances": config.crisp_asr_license_acceptances,
                    "no_speaker_labels": config.crisp_asr_no_speaker_labels,
                    "jav_mode": config.crisp_asr_jav_mode,
                    "jav_filter_vocalisations": config.crisp_asr_jav_filter_vocalisations,
                }
            )
        else:
            vad_method = resolve_vad_method(config.crisp_asr_vad_method or "")
            lid_method = None
            if config.transcribe_language == "auto" and needs_lid_pre_step(
                config.crisp_asr_backend or "", config.crisp_asr_model or ""
            ):
                lid_method = resolve_lid_method(config.crisp_asr_lid_method or "")
            asr_args.update(
                {
                    "language": config.transcribe_language,
                    "backend": backend,
                    "model": model,
                    "vad_method": vad_method,
                    "lid_method": lid_method,
                    "use_gpu": config.crisp_asr_use_gpu,
                    "use_vad": config.crisp_asr_use_vad,
                    "license_acceptances": config.crisp_asr_license_acceptances,
                    "engine_flavor": config.crisp_asr_engine_flavor,
                    "alignment_mode": config.crisp_asr_alignment_mode,
                    "aligner": config.crisp_asr_aligner,
                    "word_timestamps": config.crisp_asr_word_timestamps,
                    "separation_backend": config.crisp_asr_separation_backend,
                    "hotwords": config.crisp_asr_hotwords,
                    "hotwords_boost": config.crisp_asr_hotwords_boost,
                    "transcript_mode": config.crisp_asr_transcript_mode,
                    "no_speaker_labels": config.crisp_asr_no_speaker_labels,
                    "frequency_penalty": config.crisp_asr_frequency_penalty,
                    "chunk_seconds": config.crisp_asr_chunk_seconds,
                    "jav_mode": config.crisp_asr_jav_mode,
                    "jav_filter_vocalisations": config.crisp_asr_jav_filter_vocalisations,
                }
            )
    elif config.transcribe_model == TranscribeModelEnum.WHISPER_API:
        asr_args.update(
            {
                "language": config.transcribe_language,
                "whisper_model": config.whisper_api_model,
                "api_key": config.whisper_api_key,
                "base_url": config.whisper_api_base,
                "prompt": config.whisper_api_prompt,
            }
        )
    elif config.transcribe_model == TranscribeModelEnum.FASTER_WHISPER:
        asr_args.update(
            {
                "faster_whisper_program": config.faster_whisper_program,
                "language": config.transcribe_language,
                "whisper_model": config.faster_whisper_model,
                "model_dir": config.faster_whisper_model_dir,
                "device": config.faster_whisper_device,
                "vad_filter": config.faster_whisper_vad_filter,
                "vad_threshold": config.faster_whisper_vad_threshold,
                "vad_method": config.faster_whisper_vad_method,
                "ff_mdx_kim2": config.faster_whisper_ff_mdx_kim2,
                "one_word": config.faster_whisper_one_word,
                "prompt": config.faster_whisper_prompt,
            }
        )

    # 创建ASR实例并运行
    asr = asr_class(audio_path, **asr_args)

    asr_data = asr.run(callback=callback)

    is_jav_mode = (
        config.transcribe_model == TranscribeModelEnum.CRISP_ASR
        and bool(config.crisp_asr_jav_mode)
    )
    if is_jav_mode:
        from app.core.bk_asr.jav_subtitle_planner import plan_jav_asr_data

        asr_data = plan_jav_asr_data(
            asr_data,
            filter_vocalisations=config.crisp_asr_jav_filter_vocalisations,
            keep_speaker_labels=False,
        )
        return asr_data

    # 优化字幕显示时间 #161
    preserve_word_timing = config.need_word_time_stamp or (
        config.transcribe_model == TranscribeModelEnum.CRISP_ASR
        and (config.crisp_asr_word_timestamps or config.crisp_asr_alignment_mode != "default")
    )
    if not preserve_word_timing:
        asr_data.optimize_timing()

    return asr_data


if __name__ == "__main__":
    # 示例用法
    from app.core.entities import WhisperModelEnum

    # 创建配置
    config = TranscribeConfig(
        transcribe_model=TranscribeModelEnum.WHISPER_CPP,
        transcribe_language="zh",
        whisper_model=WhisperModelEnum.MEDIUM,
        use_asr_cache=True,
    )

    # 转录音频
    audio_file = "test.wav"

    def progress_callback(progress: int, message: str):
        print(f"Progress: {progress}%, Message: {message}")

    result = transcribe(audio_file, config, callback=progress_callback)
    print(result)
