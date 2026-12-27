import datetime
import os
from pathlib import Path
from typing import Dict
from urllib.parse import urlparse

from PyQt5.QtCore import QSettings, QThread, pyqtSignal

from app.common.config import cfg
from app.core.bk_asr.asr_data import ASRData
from app.core.bk_asr.asr_data import handle_long_path, safe_filename
from app.core.entities import (
    LLMServiceEnum,
    SubtitleConfig,
    SubtitleTask,
    TranslatorServiceEnum,
)
from app.core.subtitle_processor.split import SubtitleSplitter
from app.core.subtitle_processor.summarization import SubtitleSummarizer
from app.core.subtitle_processor.optimize import SubtitleOptimizer
from app.core.subtitle_processor.translate import TranslatorFactory, TranslatorType
from app.core.utils.logger import setup_logger
from app.core.utils.test_opanai import test_openai
from app.core.storage.cache_manager import ServiceUsageManager
from app.core.storage.database import DatabaseManager
from app.config import CACHE_PATH

# 配置日志
logger = setup_logger("subtitle_optimization_thread")


class SubtitleThread(QThread):
    finished = pyqtSignal(str, str)
    progress = pyqtSignal(int, str)
    update = pyqtSignal(dict)
    update_all = pyqtSignal(dict)
    error = pyqtSignal(str)
    MAX_DAILY_LLM_CALLS = 30

    def __init__(self, task: SubtitleTask):
        super().__init__()
        self.task: SubtitleTask = task
        self.subtitle_length = 0
        self.finished_subtitle_length = 0
        self.custom_prompt_text = ""
        # 初始化数据库和服务使用管理器
        self.db_manager = DatabaseManager(CACHE_PATH)
        self.service_manager = ServiceUsageManager(self.db_manager)

    def set_custom_prompt_text(self, text: str):
        self.custom_prompt_text = text

    def _setup_api_config(self) -> SubtitleConfig:
        """设置API配置，返回SubtitleConfig"""
        if self.task.subtitle_config.llm_service == LLMServiceEnum.GITHUB_COPILOT:
            model = self.task.subtitle_config.llm_model
            if not model or model.endswith(":batch"):
                raise Exception(self.tr("GitHub Copilot 不支持 :batch 模型"))
            from app.core.subtitle_processor.llm_client import test_copilot

            is_success, message, _ = test_copilot(model)
            if not is_success:
                raise Exception(message)
            return self.task.subtitle_config

        if self.task.subtitle_config.llm_service == LLMServiceEnum.ANTIGRAVITY:
            model = self.task.subtitle_config.llm_model
            if not model or model.endswith(":batch"):
                raise Exception(self.tr("Antigravity CLI 不支持 :batch 模型"))
            from app.core.subtitle_processor.llm_client import test_antigravity

            is_success, message, _ = test_antigravity(model)
            if not is_success:
                raise Exception(message)
            return self.task.subtitle_config

        if self.task.subtitle_config.llm_service == LLMServiceEnum.GEMINI:
            model = self.task.subtitle_config.llm_model
            if not model or model.endswith(":batch"):
                raise Exception(self.tr("Gemini API 不支持 :batch 模型"))
            if not self.task.subtitle_config.api_key:
                raise Exception(self.tr("Gemini API Key 未配置，请检查LLM配置"))
            from app.core.subtitle_processor.llm_client import test_gemini

            is_success, message, _ = test_gemini(
                self.task.subtitle_config.base_url,
                self.task.subtitle_config.api_key,
                model,
            )
            if not is_success:
                raise Exception(
                    self.tr("（字幕断句或字幕修正需要大模型）\nGemini API 测试失败: ")
                    + message
                )
            return self.task.subtitle_config

        public_base_url = "https://ddg.bkfeng.top/v1"
        if self.task.subtitle_config.base_url == public_base_url:
            # 检查是否可以使用服务

            if not self.service_manager.check_service_available(
                "llm", self.MAX_DAILY_LLM_CALLS
            ):
                raise Exception(
                    self.tr(
                        f"公益LLM服务已达到每日使用限制 {self.MAX_DAILY_LLM_CALLS} 次，建议使用自己的API"
                    )
                )
            self.task.subtitle_config.thread_num = 5
            self.task.subtitle_config.batch_size = 10
            return self.task.subtitle_config

        if self.task.subtitle_config.base_url and self.task.subtitle_config.api_key:
            if (
                self.task.subtitle_config.llm_model.endswith(":batch")
                and urlparse(self.task.subtitle_config.base_url).hostname
                != "openrouter.ai"
            ):
                raise Exception(self.tr(":batch 模型目前仅支持 OpenRouter API"))
            validation_model = self.task.subtitle_config.llm_model.removesuffix(
                ":batch"
            )
            if not test_openai(
                self.task.subtitle_config.base_url,
                self.task.subtitle_config.api_key,
                validation_model,
            )[0]:
                raise Exception(
                    self.tr(
                        "（字幕断句或字幕修正需要大模型）\nOpenAI API 测试失败, 请检查LLM配置"
                    )
                )
            # 增加服务使用次数
            if self.task.subtitle_config.base_url == public_base_url:
                self.service_manager.increment_usage("llm", self.MAX_DAILY_LLM_CALLS)
            return self.task.subtitle_config
        else:
            raise Exception(
                self.tr(
                    "（字幕断句或字幕修正需要大模型）\nOpenAI API 未配置, 请检查LLM配置"
                )
            )

    def run(self):
        try:
            logger.info(f"\n===========字幕处理任务开始===========")
            logger.info(f"时间：{datetime.datetime.now()}")

            # 字幕文件路径检查、对断句字幕路径进行定义
            subtitle_path = self.task.subtitle_path
            output_name = safe_filename(
                Path(subtitle_path)
                .stem.replace("【原始字幕】", "")
                .replace("【下载字幕】", "")
            )
            split_path = str(
                Path(subtitle_path).parent / f"【断句字幕】{output_name}.srt"
            )
            assert subtitle_path is not None, self.tr("字幕文件路径为空")

            subtitle_config = self.task.subtitle_config
            interactive_model = subtitle_config.llm_model.removesuffix(":batch")

            asr_data = ASRData.from_subtitle_file(subtitle_path)

            # 1. 分割成字词级时间戳（对于非断句字幕且开启分割选项；JAV 模式跳过）
            if (
                not subtitle_config.jav_mode
                and subtitle_config.need_split
                and not asr_data.is_word_timestamp()
            ):
                asr_data.split_to_word_segments()

            # 获取API配置，会先检查可用性（优先使用设置的API，其次使用自带的公益API）
            need_llm_split = (not subtitle_config.jav_mode) and asr_data.is_word_timestamp()
            if (
                subtitle_config.need_optimize
                or need_llm_split
                or (
                    (
                        subtitle_config.need_translate
                        and subtitle_config.translator_service
                        not in [
                            TranslatorServiceEnum.DEEPLX,
                            TranslatorServiceEnum.BING,
                            TranslatorServiceEnum.GOOGLE,
                            TranslatorServiceEnum.SAKANA,
                            TranslatorServiceEnum.CRISP_ASR,
                        ]
                    )
                )
            ):
                self.progress.emit(2, self.tr("开始验证API配置..."))
                subtitle_config = self._setup_api_config()
                if subtitle_config.llm_service not in (
                    LLMServiceEnum.GITHUB_COPILOT,
                    LLMServiceEnum.ANTIGRAVITY,
                ):
                    os.environ["OPENAI_BASE_URL"] = subtitle_config.base_url
                    os.environ["OPENAI_API_KEY"] = subtitle_config.api_key

            # 2. 重新断句（对于字词级字幕；JAV 模式已通过日文规则分句，跳过 LLM 分段）
            if need_llm_split:
                self.progress.emit(5, self.tr("字幕断句..."))
                logger.info("正在字幕断句...")
                splitter = SubtitleSplitter(
                    thread_num=subtitle_config.thread_num,
                    model=interactive_model,
                    temperature=0.3,
                    timeout=120,
                    retry_times=3,
                    split_type=subtitle_config.split_type,
                    max_word_count_cjk=subtitle_config.max_word_count_cjk,
                    max_word_count_english=subtitle_config.max_word_count_english,
                    llm_service=subtitle_config.llm_service,
                )
                asr_data = splitter.split_subtitle(asr_data)
                asr_data.save(save_path=split_path)
                self.update_all.emit(asr_data.to_json())

            # 3. 优化字幕
            custom_prompt = subtitle_config.custom_prompt_text
            if subtitle_config.jav_mode:
                from app.core.bk_asr.jav_subtitle_planner import (
                    build_jav_translation_prompt,
                )

                custom_prompt = build_jav_translation_prompt(
                    subtitle_config.jav_translation_style,
                    custom_prompt or "",
                )
            self.subtitle_length = len(asr_data.segments)

            if subtitle_config.need_optimize:
                self.progress.emit(0, self.tr("优化字幕..."))
                logger.info("正在优化字幕...")
                self.finished_subtitle_length = 0  # 重置计数器
                self.optimizer = SubtitleOptimizer(
                    custom_prompt=custom_prompt,
                    model=subtitle_config.llm_model,
                    batch_num=subtitle_config.batch_size,
                    thread_num=subtitle_config.thread_num,
                    update_callback=self.callback,
                    llm_service=subtitle_config.llm_service,
                )
                asr_data = self.optimizer.optimize_subtitle(asr_data)
                self.update_all.emit(asr_data.to_json())

            # 4. 翻译字幕
            translator_map = {
                TranslatorServiceEnum.OPENAI: TranslatorType.OPENAI,
                TranslatorServiceEnum.DEEPLX: TranslatorType.DEEPLX,
                TranslatorServiceEnum.BING: TranslatorType.BING,
                TranslatorServiceEnum.GOOGLE: TranslatorType.GOOGLE,
                TranslatorServiceEnum.SAKANA: TranslatorType.SAKANA,
                TranslatorServiceEnum.CRISP_ASR: TranslatorType.CRISP_ASR,
            }
            if subtitle_config.need_translate:
                self.progress.emit(0, self.tr("翻译字幕..."))
                logger.info("正在翻译字幕...")
                self.finished_subtitle_length = 0  # 重置计数器
                os.environ["DEEPLX_ENDPOINT"] = subtitle_config.deeplx_endpoint
                self.translator = TranslatorFactory.create_translator(
                    translator_type=translator_map[subtitle_config.translator_service],
                    thread_num=subtitle_config.thread_num,
                    batch_num=subtitle_config.batch_size,
                    target_language=subtitle_config.target_language,
                    source_language=subtitle_config.source_language,
                    model=subtitle_config.llm_model,
                    custom_prompt=custom_prompt,
                    is_reflect=subtitle_config.need_reflect,
                    update_callback=self.callback,
                    llm_service=subtitle_config.llm_service,
                    crisp_asr_translate_model=subtitle_config.crisp_asr_translate_model,
                    crisp_asr_engine_flavor=subtitle_config.crisp_asr_engine_flavor,
                    crisp_asr_use_gpu=subtitle_config.crisp_asr_use_gpu,
                )
                asr_data = self.translator.translate_subtitle(asr_data)
                # 移除末尾标点符号
                if subtitle_config.need_remove_punctuation:
                    asr_data.remove_punctuation()
                self.update_all.emit(asr_data.to_json())
                # 保存翻译结果(单语、双语)
                if self.task.need_next_task and self.task.video_path:
                    for subtitle_layout in ["原文在上", "译文在上", "仅原文", "仅译文"]:
                        save_path = str(
                            Path(self.task.subtitle_path).parent
                            / f"{safe_filename(Path(self.task.video_path).stem)}-{subtitle_layout}.srt"
                        )
                        asr_data.save(
                            save_path=save_path,
                            ass_style=subtitle_config.subtitle_style,
                            layout=subtitle_layout,
                        )
                        logger.info(f"字幕保存到 {save_path}")

            # 5. 保存字幕
            asr_data.save(
                save_path=self.task.output_path,
                ass_style=subtitle_config.subtitle_style,
                layout=subtitle_config.subtitle_layout,
            )
            logger.info(f"字幕保存到 {self.task.output_path}")

            # 6. 文件移动与清理
            if self.task.need_next_task and self.task.video_path:
                # 保存srt/ass文件到视频目录（对于全流程任务）
                video_stem = safe_filename(Path(self.task.video_path).stem)
                save_srt_path = (
                    Path(self.task.video_path).parent / f"{video_stem}.srt"
                )
                asr_data.to_srt(
                    save_path=handle_long_path(str(save_srt_path)),
                    layout=subtitle_config.subtitle_layout,
                )
            else:
                # 删除断句文件（对于仅字幕任务）
                split_path = str(
                    Path(self.task.subtitle_path).parent
                    / f"【智能断句】{Path(self.task.subtitle_path).stem}.srt"
                )
                if os.path.exists(split_path):
                    os.remove(split_path)

            self.progress.emit(100, self.tr("优化完成"))
            logger.info("优化完成")
            self.finished.emit(self.task.video_path, self.task.output_path)
        except Exception as e:
            logger.exception(f"优化失败: {str(e)}")
            self.error.emit(str(e))
            self.progress.emit(100, self.tr("优化失败"))

    def callback(self, result: Dict):
        self.finished_subtitle_length += len(result)
        # 简单计算当前进度（0-100%）
        progress = min(
            int((self.finished_subtitle_length / self.subtitle_length) * 100), 100
        )
        self.progress.emit(progress, self.tr("{0}% 处理字幕").format(progress))
        self.update.emit(result)

    def stop(self):
        """停止所有处理"""
        try:
            if hasattr(self, "translator"):
                try:
                    self.translator.stop()
                except Exception as e:
                    logger.error(f"停止翻译器时出错：{str(e)}")

            # 先停止优化器
            if hasattr(self, "optimizer"):
                try:
                    self.optimizer.stop()
                except Exception as e:
                    logger.error(f"停止优化器时出错：{str(e)}")

            # 终止线程
            self.terminate()
            # 等待最多3秒
            if not self.wait(3000):
                logger.warning("线程未能在3秒内正常停止")

            # 发送进度信号
            self.progress.emit(100, self.tr("已终止"))

        except Exception as e:
            logger.error(f"停止线程时出错：{str(e)}")
            self.progress.emit(100, self.tr("终止时发生错误"))
