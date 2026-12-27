import hashlib
from string import Template
from typing import Callable, Dict, Optional, List, Any, Union
import logging
from pathlib import Path
import os
import retry
from concurrent.futures import ThreadPoolExecutor, as_completed
from abc import ABC, abstractmethod
from enum import Enum
from openai import OpenAI
import json
from dataclasses import dataclass
from functools import lru_cache
import signal
import requests
import re
import html
import random
import time
from urllib.parse import quote

from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.subtitle_processor.openrouter_batch import (
    OpenRouterBatchRunner,
    parse_chat_completion_content,
)
from app.core.subtitle_processor.llm_client import create_llm_client
from app.core.entities import LLMServiceEnum
from app.core.utils import json_repair
from app.core.subtitle_processor.prompt import (
    TRANSLATE_PROMPT,
    REFLECT_TRANSLATE_PROMPT,
    SINGLE_TRANSLATE_PROMPT,
)
from app.core.subtitle_processor.sakana_translate_client import (
    SakanaTranslateClient,
    SakanaTranslateError,
)
from app.core.storage.cache_manager import CacheManager
from app.config import CACHE_PATH
from app.core.utils.logger import setup_logger


logger = setup_logger("subtitle_translator")


class TranslatorType(Enum):
    """翻译器类型"""

    OPENAI = "openai"
    GOOGLE = "google"
    BING = "bing"
    DEEPLX = "deeplx"
    SAKANA = "sakana"
    CRISP_ASR = "crisp_asr"


class BaseTranslator(ABC):
    """翻译器基类"""

    def __init__(
        self,
        thread_num: int = 10,
        batch_num: int = 20,
        target_language: str = "Chinese",
        retry_times: int = 3,
        timeout: int = 120,
        update_callback: Optional[Callable] = None,
        custom_prompt: Optional[str] = None,
    ):
        self.thread_num = thread_num
        self.batch_num = batch_num
        self.target_language = target_language
        self.retry_times = retry_times
        self.timeout = timeout
        self.is_running = True
        self.update_callback = update_callback
        self.custom_prompt = custom_prompt
        self._init_thread_pool()
        self.cache_manager = CacheManager(CACHE_PATH)

    def _init_thread_pool(self):
        """初始化线程池"""
        self.executor = ThreadPoolExecutor(max_workers=self.thread_num)
        import atexit

        atexit.register(self.stop)

    def translate_subtitle(self, subtitle_data: Union[str, ASRData]) -> ASRData:
        """翻译字幕文件"""
        try:
            # 读取字幕文件
            if isinstance(subtitle_data, str):
                asr_data = ASRData.from_subtitle_file(subtitle_data)
            else:
                asr_data = subtitle_data

            # 将ASRData转换为字典格式
            subtitle_dict = {
                str(i): seg.text for i, seg in enumerate(asr_data.segments, 1)
            }

            # 分批处理字幕
            chunks = self._split_chunks(subtitle_dict)

            # 多线程翻译
            translated_dict = self._parallel_translate(chunks)

            # 创建新的ASRDataSeg列表
            new_segments = self._create_segments(asr_data.segments, translated_dict)

            return ASRData(new_segments)
        except Exception as e:
            logger.error(f"翻译失败：{str(e)}")
            raise RuntimeError(f"翻译失败：{str(e)}")

    def _split_chunks(self, subtitle_dict: Dict[str, str]) -> List[Dict[str, str]]:
        """将字幕分割成块"""
        items = list(subtitle_dict.items())
        return [
            dict(items[i : i + self.batch_num])
            for i in range(0, len(items), self.batch_num)
        ]

    def _parallel_translate(self, chunks: List[Dict[str, str]]) -> Dict[str, str]:
        """并行翻译所有块"""
        future_chunks: Dict[Any, Dict[str, str]] = {}
        translated_dict = {}

        for chunk in chunks:
            future = self.executor.submit(self._safe_translate_chunk, chunk)
            future_chunks[future] = chunk

        for future in as_completed(future_chunks):
            if not self.is_running:
                logger.info("翻译器已停止运行，退出翻译")
                break
            try:
                result = future.result()
                translated_dict.update(result)
            except Exception as e:
                logger.error(f"翻译块失败：{str(e)}")
                # 对于失败的块，保留原文
                for k, v in future_chunks[future].items():
                    translated_dict[k] = f"{v}||ERROR"

        return translated_dict

    def _safe_translate_chunk(self, chunk: Dict[str, str]) -> Dict[str, str]:
        """安全的翻译块，包含重试逻辑"""
        for i in range(self.retry_times):
            if not self.is_running:
                break
            try:
                result = self._translate_chunk(chunk)
                if self.update_callback:
                    self.update_callback(result)
                return result
            except Exception as e:
                if i == self.retry_times - 1 or not self.is_running:
                    raise
                sleep_s = min(1.5 * (2 ** i), 10.0)
                logger.warning(f"翻译重试 {i+1}/{self.retry_times}: {str(e)}")
                time.sleep(sleep_s)
        raise RuntimeError("翻译器已停止运行")

    @staticmethod
    def _create_segments(
        original_segments: List[ASRDataSeg], translated_dict: Dict[str, str]
    ) -> List[ASRDataSeg]:
        """创建新的字幕段"""
        for i, seg in enumerate(original_segments, 1):
            try:
                seg.translated_text = translated_dict[str(i)]  # 设置翻译文本
            except Exception as e:
                logger.error(f"创建新的字幕段失败：{str(e)}")
                seg.translated_text = seg.text
        return original_segments

    @abstractmethod
    def _translate_chunk(self, subtitle_chunk: Dict[str, str]) -> Dict[str, str]:
        """翻译字幕块"""
        pass

    def stop(self):
        """停止翻译器"""
        if not self.is_running:
            return

        logger.info("正在停止翻译器...")
        self.is_running = False
        if hasattr(self, "executor") and self.executor is not None:
            try:
                self.executor.shutdown(wait=False, cancel_futures=True)
            except Exception as e:
                logger.error(f"关闭线程池时出错：{str(e)}")
            finally:
                self.executor = None


class OpenAITranslator(BaseTranslator):
    """OpenAI翻译器"""

    BATCH_POLL_INTERVAL = 10

    def __init__(
        self,
        thread_num: int = 10,
        batch_num: int = 20,
        target_language: str = "Chinese",
        model: str = "gpt-4o-mini",
        custom_prompt: str = "",
        is_reflect: bool = False,
        temperature: float = 0.7,
        timeout: int = 120,
        retry_times: int = 3,
        update_callback: Optional[Callable] = None,
        llm_service: Optional[LLMServiceEnum] = None,
    ):
        super().__init__(
            thread_num=thread_num,
            batch_num=batch_num,
            target_language=target_language,
            retry_times=retry_times,
            timeout=timeout,
            update_callback=update_callback,
        )

        self._init_client(llm_service)
        self.model = model
        self.custom_prompt = custom_prompt
        self.is_reflect = is_reflect
        self.temperature = temperature

    def _init_client(self, llm_service: Optional[LLMServiceEnum] = None):
        """初始化OpenAI客户端"""
        base_url = os.getenv("OPENAI_BASE_URL")
        api_key = os.getenv("OPENAI_API_KEY")
        self.base_url = base_url
        self.api_key = api_key
        self.client = create_llm_client(llm_service, base_url, api_key)

    def _parallel_translate(self, chunks: List[Dict[str, str]]) -> Dict[str, str]:
        if not self.model.endswith(":batch"):
            return super()._parallel_translate(chunks)
        return self._translate_openrouter_batch(chunks)

    def _get_prompt(self) -> str:
        prompt = REFLECT_TRANSLATE_PROMPT if self.is_reflect else TRANSLATE_PROMPT
        return Template(prompt).safe_substitute(
            target_language=self.target_language, custom_prompt=self.custom_prompt
        )

    def _translate_openrouter_batch(
        self, chunks: List[Dict[str, str]]
    ) -> Dict[str, str]:
        prompt = self._get_prompt()
        prompt_hash = hashlib.md5(prompt.encode()).hexdigest()
        cache_params = {
            "target_language": self.target_language,
            "is_reflect": self.is_reflect,
            "temperature": self.temperature,
            "prompt_hash": prompt_hash,
        }
        translated_dict = {}
        pending_chunks = {}
        batch_requests = []
        base_model = self.model.removesuffix(":batch")

        for chunk_index, chunk in enumerate(chunks):
            cache_key = json.dumps(chunk, ensure_ascii=False)
            cache_result = self.cache_manager.get_llm_result(
                cache_key, self.model, **cache_params
            )
            if cache_result:
                parsed_result = self._normalize_result(json.loads(cache_result))
                translated_dict.update(parsed_result)
                if self.update_callback:
                    self.update_callback(parsed_result)
                continue

            custom_id = f"subtitle-chunk-{chunk_index}"
            pending_chunks[custom_id] = (chunk, cache_key)
            batch_requests.append(
                {
                    "custom_id": custom_id,
                    "body": {
                        "model": base_model,
                        "messages": [
                            {"role": "system", "content": prompt},
                            {
                                "role": "user",
                                "content": json.dumps(chunk, ensure_ascii=False),
                            },
                        ],
                        "temperature": self.temperature,
                    },
                }
            )

        if not batch_requests:
            return translated_dict

        runner = OpenRouterBatchRunner(
            self.base_url,
            self.api_key,
            self.timeout,
            self.BATCH_POLL_INTERVAL,
            getattr(self, "batch_state_dir", None),
        )
        batch = runner.run(
            base_model,
            batch_requests,
            "translation",
            lambda: self.is_running,
            {
                "model": self.model,
                "chunks": chunks,
                "prompt": prompt,
                "temperature": self.temperature,
            },
        )

        results_by_id = {
            result.get("custom_id"): result
            for result in batch.data.get("results", [])
        }
        for custom_id, (chunk, cache_key) in pending_chunks.items():
            batch_result = results_by_id.get(custom_id)
            if not batch_result:
                raise RuntimeError(f"OpenRouter batch 缺少结果：{custom_id}")
            raw_result = self._parse_batch_result(batch_result)
            if len(raw_result) != len(chunk):
                raise RuntimeError(f"OpenRouter batch 翻译结果数量不匹配：{custom_id}")
            self.cache_manager.set_llm_result(
                cache_key,
                json.dumps(raw_result, ensure_ascii=False),
                self.model,
                **cache_params,
            )
            normalized_result = self._normalize_result(raw_result)
            translated_dict.update(normalized_result)
            if self.update_callback:
                self.update_callback(normalized_result)

        runner.mark_processed(batch)
        return translated_dict

    def _parse_batch_result(self, batch_result: Dict[str, Any]) -> Dict[str, Any]:
        return json_repair.loads(parse_chat_completion_content(batch_result))

    def _normalize_result(self, result: Dict[str, Any]) -> Dict[str, str]:
        if self.is_reflect:
            return {k: f"{v['revised_translation']}" for k, v in result.items()}
        return {k: f"{v}" for k, v in result.items()}

    def _translate_chunk(self, subtitle_chunk: Dict[str, str]) -> Dict[str, str]:
        """翻译字幕块"""
        logger.info(
            f"[+]正在翻译字幕：{next(iter(subtitle_chunk))} - {next(reversed(subtitle_chunk))}"
        )

        # 获取提示词
        prompt = self._get_prompt()
        prompt_hash = hashlib.md5(prompt.encode()).hexdigest()

        try:
            # 检查缓存
            cache_params = {
                "target_language": self.target_language,
                "is_reflect": self.is_reflect,
                "temperature": self.temperature,
                "prompt_hash": prompt_hash,
            }
            cache_key = f"{json.dumps(subtitle_chunk, ensure_ascii=False)}"
            cache_result = self.cache_manager.get_llm_result(
                cache_key,
                self.model,
                **cache_params,
            )

            result = {}
            if cache_result:
                result = json.loads(cache_result)
            else:
                batch_attempts = 2
                last_batch_error: Optional[Exception] = None
                for attempt in range(batch_attempts):
                    if not self.is_running:
                        raise RuntimeError("翻译器已停止运行")
                    try:
                        # 调用API翻译
                        response = self._call_api(
                            prompt, json.dumps(subtitle_chunk, ensure_ascii=False)
                        )
                        # 解析结果
                        parsed = json_repair.loads(response.choices[0].message.content)
                        # 检查翻译结果数量是否匹配
                        if not isinstance(parsed, dict) or len(parsed) != len(subtitle_chunk):
                            logger.warning(f"翻译结果数量不匹配，将使用单条翻译模式重试")
                            return self._translate_chunk_single(subtitle_chunk)
                        result = parsed
                        last_batch_error = None
                        break
                    except Exception as batch_err:
                        last_batch_error = batch_err
                        if attempt < batch_attempts - 1 and self.is_running:
                            sleep_s = 2.0 * (attempt + 1)
                            logger.warning(
                                f"翻译块调用失败，{sleep_s:.1f}s 后重试 ({attempt + 1}/{batch_attempts}): {batch_err}"
                            )
                            time.sleep(sleep_s)
                if last_batch_error is not None:
                    raise last_batch_error

                # 保存到缓存（缓存写入失败不应丢弃已完成的翻译结果）
                try:
                    self.cache_manager.set_llm_result(
                        cache_key,
                        json.dumps(result, ensure_ascii=False),
                        self.model,
                        **cache_params,
                    )
                except Exception as cache_err:
                    logger.warning(f"写入翻译缓存失败: {cache_err}")

            if self.is_reflect:
                result = {k: f"{v['revised_translation']}" for k, v in result.items()}
            else:
                result = {k: f"{v}" for k, v in result.items()}

            return result
        except Exception as e:
            try:
                return self._translate_chunk_single(subtitle_chunk)
            except Exception as e:
                logger.error(f"翻译失败：{str(e)}")
                raise RuntimeError(f"OpenAI API调用失败：{str(e)}")

    def _translate_chunk_single(self, subtitle_chunk: Dict[str, str]) -> Dict[str, str]:
        """单条翻译模式"""
        result = {}
        single_prompt = Template(SINGLE_TRANSLATE_PROMPT).safe_substitute(
            target_language=self.target_language
        )
        prompt_hash = hashlib.md5(single_prompt.encode()).hexdigest()
        max_attempts = max(self.retry_times, 3)
        for idx, text in subtitle_chunk.items():
            if not self.is_running:
                break
            cache_params = {
                "target_language": self.target_language,
                "is_reflect": self.is_reflect,
                "temperature": self.temperature,
                "prompt_hash": prompt_hash,
            }
            cache_result = self.cache_manager.get_llm_result(
                f"{text}", self.model, **cache_params
            )
            if cache_result:
                result[idx] = cache_result
                continue

            translated_text: Optional[str] = None
            last_err: Optional[Exception] = None
            for attempt in range(max_attempts):
                if not self.is_running:
                    break
                try:
                    response = self._call_api(single_prompt, text)
                    candidate = response.choices[0].message.content.strip()

                    # 删除 DeepSeek-R1 等推理模型的思考过程 #300
                    candidate = re.sub(
                        r"<think>.*?</think>", "", candidate, flags=re.DOTALL
                    )
                    translated_text = candidate.strip()
                    last_err = None
                    break
                except Exception as e:
                    last_err = e
                    if attempt < max_attempts - 1 and self.is_running:
                        sleep_s = min(
                            2.0 * (2 ** attempt) + random.uniform(0, 0.5), 20.0
                        )
                        logger.warning(
                            f"单条翻译重试 {idx} ({attempt + 1}/{max_attempts}), "
                            f"{sleep_s:.1f}s 后重试: {str(e)}"
                        )
                        time.sleep(sleep_s)

            if translated_text is not None:
                result[idx] = translated_text
                # 保存到缓存（缓存写入失败不应丢弃已完成的翻译结果）
                try:
                    self.cache_manager.set_llm_result(
                        f"{text}",
                        translated_text,
                        self.model,
                        **cache_params,
                    )
                except Exception as cache_err:
                    logger.warning(f"写入单条翻译缓存失败 {idx}: {cache_err}")
            else:
                logger.error(f"单条翻译失败 {idx}: {str(last_err)}")
                result[idx] = "ERROR"  # 如果翻译失败，返回错误标记

        return result

    def _call_api(self, prompt: str, user_content: Dict[str, str]) -> Any:
        """调用OpenAI API"""
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": user_content},
        ]

        return self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            timeout=self.timeout,
        )

    def _parse_response(self, response: Any) -> Dict[str, str]:
        """解析API响应"""
        try:
            result = json_repair.loads(response.choices[0].message.content)
            if self.is_reflect:
                return {k: v["revised_translation"] for k, v in result.items()}
            return result
        except Exception as e:
            raise ValueError(f"解析翻译结果失败：{str(e)}")


class GoogleTranslator(BaseTranslator):
    """谷歌翻译器"""

    def __init__(
        self,
        thread_num: int = 10,
        batch_num: int = 20,
        target_language: str = "Chinese",
        retry_times: int = 1,
        timeout: int = 20,
        update_callback: Optional[Callable] = None,
    ):
        super().__init__(
            thread_num=thread_num,
            batch_num=batch_num,
            target_language=target_language,
            retry_times=retry_times,
            timeout=timeout,
            update_callback=update_callback,
        )
        self.session = requests.Session()
        self.endpoint = "http://translate.google.com/m"
        self.headers = {
            "User-Agent": "Mozilla/4.0 (compatible;MSIE 6.0;Windows NT 5.1;SV1;.NET CLR 1.1.4322;.NET CLR 2.0.50727;.NET CLR 3.0.04506.30)"
        }
        self.lang_map = {
            "简体中文": "zh-CN",
            "繁体中文": "zh-TW",
            "英语": "en",
            "日本語": "ja",
            "韩语": "ko",
            "粤语": "yue",
            "法语": "fr",
            "德语": "de",
            "西班牙语": "es",
            "俄语": "ru",
            "葡萄牙语": "pt",
            "土耳其语": "tr",
        }

    def _translate_chunk(self, subtitle_chunk: Dict[str, str]) -> Dict[str, str]:
        """翻译字幕块"""
        result = {}
        if self.target_language in self.lang_map.values():
            target_lang = self.target_language
        else:
            target_lang = self.lang_map.get(self.target_language, "zh-CN")

        for idx, text in subtitle_chunk.items():
            try:
                # 检查缓存
                cache_params = {"target_language": target_lang}
                cache_result = self.cache_manager.get_translation(
                    text, TranslatorType.GOOGLE.value, **cache_params
                )

                if cache_result:
                    result[idx] = cache_result
                    logger.info(f"使用缓存的Google翻译结果：{idx}")
                    continue

                text = text[:5000]  # google translate max length
                response = self.session.get(
                    self.endpoint,
                    params={"tl": target_lang, "sl": "auto", "q": text},
                    headers=self.headers,
                    timeout=self.timeout,
                )

                if response.status_code == 400:
                    result[idx] = "TRANSLATION ERROR"
                    continue

                response.raise_for_status()
                re_result = re.findall(
                    r'(?s)class="(?:t0|result-container)">(.*?)<', response.text
                )
                if re_result:
                    translated_text = html.unescape(re_result[0])
                    # 保存到缓存
                    self.cache_manager.set_translation(
                        text,
                        translated_text,
                        TranslatorType.GOOGLE.value,
                        **cache_params,
                    )
                    result[idx] = translated_text
                else:
                    result[idx] = "ERROR"
                    logger.warning(f"无法从Google翻译响应中提取翻译结果: {idx}")
            except Exception as e:
                logger.error(f"Google翻译失败 {idx}: {str(e)}")
                result[idx] = "ERROR"
        return result


class BingTranslator(BaseTranslator):
    """必应翻译器"""

    def __init__(
        self,
        thread_num: int = 10,
        batch_num: int = 20,
        target_language: str = "Chinese",
        retry_times: int = 1,
        timeout: int = 20,
        update_callback: Optional[Callable] = None,
    ):
        super().__init__(
            thread_num=thread_num,
            batch_num=batch_num,
            target_language=target_language,
            retry_times=retry_times,
            timeout=timeout,
            update_callback=update_callback,
        )
        self.session = requests.Session()
        self.auth_endpoint = "https://edge.microsoft.com/translate/auth"
        self.translate_endpoint = (
            "https://api-edge.cognitive.microsofttranslator.com/translate"
        )
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0",
        }
        self.lang_map = {
            "简体中文": "zh-Hans",
            "繁体中文": "zh-Hant",
            "英语": "en",
            "日本語": "ja",
            "韩语": "ko",
            "粤语": "yue",
            "法语": "fr",
            "德语": "de",
            "西班牙语": "es",
            "俄语": "ru",
            "葡萄牙语": "pt",
            "土耳其语": "tr",
            "Chinese": "zh-Hans",
            "English": "en",
            "Japanese": "ja",
            "Korean": "ko",
            "French": "fr",
            "German": "de",
            "Russian": "ru",
            "Spanish": "es",
        }
        self._init_session()

    def _init_session(self):
        """初始化会话，获取必要的token"""
        try:
            response = self.session.get(self.auth_endpoint, timeout=self.timeout)
            response.raise_for_status()
            self.auth_token = response.text
            self.headers["authorization"] = f"Bearer {self.auth_token}"
        except Exception as e:
            logger.error(f"初始化必应翻译会话失败: {str(e)}")
            raise RuntimeError(f"初始化必应翻译会话失败: {str(e)}")

    def _translate_chunk(self, subtitle_chunk: Dict[str, str]) -> Dict[str, str]:
        """翻译字幕块"""
        result = {}
        if self.target_language in self.lang_map.values():
            target_lang = self.target_language
        else:
            target_lang = self.lang_map.get(self.target_language, "zh-Hans")

        # 准备批量翻译的数据
        texts_to_translate = []
        idx_map = []

        for idx, text in subtitle_chunk.items():
            # 检查缓存
            cache_params = {"target_language": target_lang}
            cache_result = self.cache_manager.get_translation(
                text, TranslatorType.BING.value, **cache_params
            )

            if cache_result:
                result[idx] = cache_result
                logger.debug(f"使用缓存的Bing翻译结果：{idx}")
            else:
                texts_to_translate.append({"Text": text[:5000]})  # 限制文本长度
                idx_map.append(idx)

        if texts_to_translate:
            try:
                params = {
                    "to": target_lang,
                    "api-version": "3.0",
                    "includeSentenceLength": "true",
                }

                response = self.session.post(
                    self.translate_endpoint,
                    params=params,
                    headers=self.headers,
                    json=texts_to_translate,
                    timeout=self.timeout,
                )
                response.raise_for_status()
                translations = response.json()

                # 处理翻译结果
                for i, translation in enumerate(translations):
                    idx = idx_map[i]
                    translated_text = translation["translations"][0]["text"]

                    # 保存到缓存
                    original_text = texts_to_translate[i]["Text"]
                    self.cache_manager.set_translation(
                        original_text,
                        translated_text,
                        TranslatorType.BING.value,
                        **{"target_language": target_lang},
                    )

                    result[idx] = translated_text

            except Exception as e:
                logger.error(f"必应翻译失败: {str(e)}")
                # 如果是token过期，尝试重新初始化会话
                if "token" in str(e).lower() or response.status_code in [401, 403]:
                    try:
                        self._init_session()
                    except Exception as e:
                        logger.error(f"重新初始化必应翻译会话失败: {str(e)}")
                # 对于失败的翻译，标记为错误
                for idx in idx_map:
                    if idx not in result:
                        result[idx] = "ERROR"

        return result


class DeepLXTranslator(BaseTranslator):
    """DeepLX翻译器"""

    def __init__(
        self,
        thread_num: int = 10,
        batch_num: int = 20,
        target_language: str = "Chinese",
        retry_times: int = 1,
        timeout: int = 20,
        update_callback: Optional[Callable] = None,
    ):
        super().__init__(
            thread_num=thread_num,
            batch_num=batch_num,
            target_language=target_language,
            retry_times=retry_times,
            timeout=timeout,
            update_callback=update_callback,
        )
        self.session = requests.Session()
        self.endpoint = os.getenv("DEEPLX_ENDPOINT", "https://api.deeplx.org/translate")
        self.lang_map = {
            "简体中文": "zh",
            "繁体中文": "zh-TW",
            "英语": "en",
            "日本語": "ja",
            "韩语": "ko",
            "法语": "fr",
            "德语": "de",
            "西班牙语": "es",
            "俄语": "ru",
            "葡萄牙语": "pt",
            "土耳其语": "tr",
            "Chinese": "zh",
            "English": "en",
            "Japanese": "ja",
            "Korean": "ko",
            "French": "fr",
            "German": "de",
            "Spanish": "es",
            "Russian": "ru",
        }

    def _translate_chunk(self, subtitle_chunk: Dict[str, str]) -> Dict[str, str]:
        """翻译字幕块"""
        result = {}
        if self.target_language in self.lang_map.values():
            target_lang = self.target_language
        else:
            target_lang = self.lang_map.get(self.target_language, "zh").lower()

        for idx, text in subtitle_chunk.items():
            try:
                # 检查缓存
                cache_params = {
                    "target_language": target_lang,
                    "endpoint": self.endpoint,
                }
                cache_result = self.cache_manager.get_translation(
                    text, TranslatorType.DEEPLX.value, **cache_params
                )

                if cache_result:
                    result[idx] = cache_result
                    logger.info(f"使用缓存的DeepLX翻译结果：{idx}")
                    continue

                response = self.session.post(
                    self.endpoint,
                    json={
                        "text": text,
                        "source_lang": "auto",
                        "target_lang": target_lang,
                    },
                    timeout=self.timeout,
                )
                response.raise_for_status()
                translated_text = response.json()["data"]

                # 保存到缓存
                self.cache_manager.set_translation(
                    text, translated_text, TranslatorType.DEEPLX.value, **cache_params
                )

                result[idx] = translated_text
            except Exception as e:
                logger.error(f"DeepLX翻译失败 {idx}: {str(e)}")
                result[idx] = "ERROR"
        return result


class SakanaTranslator(BaseTranslator):
    """Sakana Translate 翻译器（非官方接口，参见 sakana_translate_client.py）"""

    # Sakana 接口仅支持这四种语言代码（不支持自动检测）
    LANG_MAP = {
        "简体中文": "zh",
        "繁体中文": "zh-Hant",
        "英语": "en",
        "日本語": "ja",
        "中文": "zh",
        "Chinese": "zh",
        "English": "en",
        "Japanese": "ja",
        "zh": "zh",
        "zh-Hant": "zh-Hant",
        "en": "en",
        "ja": "ja",
    }

    def __init__(
        self,
        thread_num: int = 3,
        batch_num: int = 1,
        target_language: str = "Chinese",
        source_language: Optional[str] = None,
        retry_times: int = 1,
        timeout: int = 30,
        update_callback: Optional[Callable] = None,
        variant: str = "casual",
    ):
        # Sakana 接口有较严格的分钟级限速，线程数/批大小不宜过高
        thread_num = min(thread_num, 3)
        batch_num = 1  # 该接口不支持批量翻译，强制逐条处理
        super().__init__(
            thread_num=thread_num,
            batch_num=batch_num,
            target_language=target_language,
            retry_times=retry_times,
            timeout=timeout,
            update_callback=update_callback,
        )
        self.client = SakanaTranslateClient(timeout=timeout)
        self.variant = variant
        self.source_language = source_language
        # 保留实例属性以兼容旧代码引用
        self.lang_map = self.LANG_MAP

        # 源语言在初始化阶段就校验，不支持则立即报错（而非等到逐条翻译时才失败）
        self.source_lang_code = self._resolve_lang_code(
            source_language, role="源语言"
        )

    @classmethod
    def _resolve_lang_code(cls, language: Optional[str], role: str) -> str:
        """将应用内部的语言名称/代码解析为 Sakana 支持的语言代码。

        Sakana Translate 只支持 en/ja/zh/zh-Hant，且不支持自动检测。
        如果传入的语言不在支持范围内，直接抛出异常提示用户改用其他翻译服务，
        而不是静默回退到某个默认语言（避免产生误导性的错误翻译）。
        """
        if language and language in cls.LANG_MAP:
            return cls.LANG_MAP[language]

        supported = "、".join(sorted(set(cls.LANG_MAP.values())))
        raise SakanaTranslateError(
            f"Sakana 翻译服务不支持当前{role}「{language}」。"
            f"该服务仅支持：{supported}（不支持自动检测），"
            f"请在设置中改用其他翻译服务（谷歌翻译/微软翻译/DeepLx/LLM大模型翻译）。"
        )

    def _translate_chunk(self, subtitle_chunk: Dict[str, str]) -> Dict[str, str]:
        """翻译字幕块（Sakana 接口不支持批量，逐条翻译）"""
        result = {}
        # 目标语言同样只允许 en/ja/zh/zh-Hant，解析失败则整块翻译失败
        target_lang = self._resolve_lang_code(self.target_language, role="目标语言")
        source_lang = self.source_lang_code

        for idx, text in subtitle_chunk.items():
            try:
                cache_params = {
                    "source_language": source_lang,
                    "target_language": target_lang,
                    "variant": self.variant,
                }
                cache_result = self.cache_manager.get_translation(
                    text, TranslatorType.SAKANA.value, **cache_params
                )
                if cache_result:
                    result[idx] = cache_result
                    logger.info(f"使用缓存的Sakana翻译结果：{idx}")
                    continue

                if not text.strip():
                    result[idx] = text
                    continue

                translated_text = self.client.translate(
                    text=text,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    variant=self.variant,
                )

                result[idx] = translated_text
                try:
                    self.cache_manager.set_translation(
                        text, translated_text, TranslatorType.SAKANA.value, **cache_params
                    )
                except Exception as cache_err:
                    logger.warning(f"写入Sakana翻译缓存失败 {idx}: {cache_err}")
            except SakanaTranslateError as e:
                logger.error(f"Sakana翻译失败 {idx}: {str(e)}")
                result[idx] = "ERROR"
            except Exception as e:
                logger.error(f"Sakana翻译失败 {idx}: {str(e)}")
                result[idx] = "ERROR"
        return result


class CrispASRTranslator(BaseTranslator):
    """CrispASR 内置本地文本翻译器（支持 Hy-MT2、Index-Translate、M2M100、MADLAD、Marian）。"""

    LLM_TRANSLATE_MODELS = frozenset({"hy-mt2", "index-translate"})

    LANG_CODE_MAP = {
        "简体中文": "zh",
        "繁体中文": "zh-TW",
        "中文": "zh",
        "粤语": "yue",
        "Cantonese": "yue",
        "英语": "en",
        "English": "en",
        "日本語": "ja",
        "日语": "ja",
        "Japanese": "ja",
        "韩语": "ko",
        "Korean": "ko",
        "法语": "fr",
        "French": "fr",
        "德语": "de",
        "German": "de",
        "西班牙语": "es",
        "Spanish": "es",
        "俄语": "ru",
        "Russian": "ru",
        "葡萄牙语": "pt",
        "Portuguese": "pt",
        "意大利语": "it",
        "Italian": "it",
        "阿拉伯语": "ar",
        "Arabic": "ar",
        "土耳其语": "tr",
        "Turkish": "tr",
        "越南语": "vi",
        "Vietnamese": "vi",
        "泰语": "th",
        "Thai": "th",
        "印尼语": "id",
        "Indonesian": "id",
        "荷兰语": "nl",
        "Dutch": "nl",
        "波兰语": "pl",
        "Polish": "pl",
        "自动检测": "auto",
    }

    LANG_NAME_EN = {
        "zh": "Simplified Chinese",
        "zh-TW": "Traditional Chinese",
        "yue": "Cantonese",
        "en": "English",
        "ja": "Japanese",
        "ko": "Korean",
        "fr": "French",
        "de": "German",
        "es": "Spanish",
        "ru": "Russian",
        "pt": "Portuguese",
        "it": "Italian",
        "ar": "Arabic",
        "tr": "Turkish",
        "vi": "Vietnamese",
        "th": "Thai",
        "id": "Indonesian",
        "nl": "Dutch",
        "pl": "Polish",
    }

    LANG_NAME_ZH = {
        "zh": "简体中文",
        "zh-TW": "繁体中文",
        "yue": "粤语",
        "en": "英语",
        "ja": "日语",
        "ko": "韩语",
        "fr": "法语",
        "de": "德语",
        "es": "西班牙语",
        "ru": "俄语",
        "pt": "葡萄牙语",
        "it": "意大利语",
        "ar": "阿拉伯语",
        "tr": "土耳其语",
        "vi": "越南语",
        "th": "泰语",
        "id": "印尼语",
        "nl": "荷兰语",
        "pl": "波兰语",
    }

    def __init__(
        self,
        thread_num: int = 1,
        batch_num: int = 1,
        target_language: str = "简体中文",
        source_language: Optional[str] = "ja",
        model: str = "hy-mt2",
        engine_flavor: str = "auto",
        use_gpu: bool = True,
        timeout: int = 120,
        update_callback: Optional[Callable] = None,
    ):
        super().__init__(
            thread_num=1,
            batch_num=1,
            target_language=target_language,
            timeout=timeout,
            update_callback=update_callback,
        )
        self.model = model or "hy-mt2"
        self.source_language = source_language or "auto"
        self.engine_flavor = engine_flavor or "auto"
        self.use_gpu = bool(use_gpu) and self.engine_flavor not in ("cpu", "cpu-legacy")
        self._server_proc = None
        self._server_url: Optional[str] = None
        self._crisp_exe: Optional[str] = None

    def _lang_code(self, language: Optional[str], fallback: str = "en") -> str:
        from app.core.entities import LANGUAGES

        if not language:
            return fallback
        if language in self.LANG_CODE_MAP:
            return self.LANG_CODE_MAP[language]
        if language in LANGUAGES:
            return LANGUAGES[language]
        low = str(language).strip().lower()
        if low in self.LANG_NAME_EN or low == "auto":
            return low
        return language

    def _resolve_crisp_exe(self) -> str:
        if self._crisp_exe:
            return self._crisp_exe
        from app.core.bk_asr.crisp_asr import CRISP_ASR_BIN, cuda_available
        from app.thread.crisp_asr_download_thread import (
            download_crisp_asr_engine_sync,
            validate_engine,
        )

        flavor = self.engine_flavor
        if not self.use_gpu:
            flavor = "cpu-legacy" if flavor == "cpu-legacy" else "cpu"
        elif flavor == "auto":
            flavor = "cuda" if cuda_available() else "cpu"

        if self.engine_flavor == "auto" and CRISP_ASR_BIN.is_file():
            try:
                validate_engine(CRISP_ASR_BIN, flavor)
                self._crisp_exe = str(CRISP_ASR_BIN)
                return self._crisp_exe
            except Exception:
                pass
        target_dir = CRISP_ASR_BIN.parent / flavor
        self._crisp_exe = download_crisp_asr_engine_sync(
            target_dir, prefer_gpu=self.use_gpu, force=False, flavor=flavor
        )
        return self._crisp_exe

    @staticmethod
    def _pick_free_port() -> int:
        import socket

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            return int(sock.getsockname()[1])

    def _resolve_llm_gguf_path(self, exe: str) -> str:
        import subprocess
        import urllib.request

        proc = subprocess.run(
            [exe, "--backend", self.model, "-m", "auto", "--dry-run-resolve"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        path_m = re.search(r"^\s*path:\s*(.+)$", out, re.MULTILINE)
        url_m = re.search(r"^\s*url:\s*(https://\S+)$", out, re.MULTILINE)
        if not path_m:
            raise RuntimeError(f"无法解析 CrispASR 翻译模型路径 ({self.model}): {out[-300:]}")
        gguf_path = Path(path_m.group(1).strip())
        if not gguf_path.is_file():
            if not url_m:
                raise RuntimeError(f"缺少本地翻译模型且无下载地址: {gguf_path}")
            gguf_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = gguf_path.with_suffix(gguf_path.suffix + ".part")
            logger.info("正在下载 CrispASR 本地翻译模型 %s -> %s", url_m.group(1), gguf_path)
            urllib.request.urlretrieve(url_m.group(1), tmp_path)
            tmp_path.replace(gguf_path)
        return str(gguf_path)

    def _build_server_command(self, exe: str, port: int) -> list[str]:
        if self.model in self.LLM_TRANSLATE_MODELS:
            gguf_path = self._resolve_llm_gguf_path(exe)
            return [
                exe,
                "--server",
                "--chat-model",
                gguf_path,
                "--chat-gpu-layers",
                "-1" if self.use_gpu else "0",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--no-warmup",
            ]
        cmd = [
            exe,
            "--server",
            "--backend",
            self.model,
            "-m",
            "auto",
            "--auto-download",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--no-warmup",
        ]
        if not self.use_gpu:
            cmd.append("--no-gpu")
        return cmd

    def _ensure_server(self) -> str:
        if self._server_url and self._server_proc and self._server_proc.poll() is None:
            return self._server_url
        import subprocess

        exe = self._resolve_crisp_exe()
        port = self._pick_free_port()
        cmd = self._build_server_command(exe, port)
        logger.info("启动 CrispASR 本地翻译服务: %s", " ".join(cmd))
        self._server_proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        base_url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 180.0
        while time.monotonic() < deadline:
            if not self.is_running:
                raise RuntimeError("翻译器已停止运行")
            if self._server_proc.poll() is not None:
                out = ""
                try:
                    out = (self._server_proc.stdout.read() or "")[-500:]
                except Exception:
                    pass
                raise RuntimeError(f"CrispASR 翻译服务启动失败 (code {self._server_proc.returncode}): {out}")
            try:
                resp = requests.get(f"{base_url}/health", timeout=2)
                if resp.status_code < 500:
                    self._server_url = base_url
                    return base_url
            except requests.RequestException:
                pass
            time.sleep(0.5)
        self._stop_server()
        raise RuntimeError("CrispASR 本地翻译服务启动超时")

    def _stop_server(self) -> None:
        proc = self._server_proc
        self._server_proc = None
        self._server_url = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()
        except Exception:
            pass

    def _build_llm_prompt(self, text: str, src_code: str, tgt_code: str) -> str:
        if self.model == "index-translate":
            src_name = self.LANG_NAME_ZH.get(src_code, "源语言")
            tgt_name = self.LANG_NAME_ZH.get(tgt_code, self.target_language)
            return f"请将以下{src_name}文本翻译为{tgt_name}，直接输出翻译结果，不要进行任何解释。\n\n{text}"
        tgt_name = self.LANG_NAME_EN.get(tgt_code, self.target_language)
        return (
            f"Translate the following text into {tgt_name}. "
            f"Note that you should only output the translated result without any additional explanation:\n\n{text}"
        )

    def _call_translate_api(self, text: str, src_code: str, tgt_code: str) -> str:
        base_url = self._ensure_server()
        if self.model in self.LLM_TRANSLATE_MODELS:
            prompt = self._build_llm_prompt(text, src_code, tgt_code)
            resp = requests.post(
                f"{base_url}/v1/chat/completions",
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                    "max_tokens": max(128, min(1024, len(text) * 4)),
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            return (
                data.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
                .strip()
            )
        api_src = "en" if src_code == "auto" else src_code
        resp = requests.post(
            f"{base_url}/v1/translate",
            json={
                "input": text,
                "source_lang": api_src.split("-")[0],
                "target_lang": tgt_code.split("-")[0],
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        return str(data.get("text") or data.get("translation") or "").strip()

    def _translate_cli_fallback(self, text: str, src_code: str, tgt_code: str) -> str:
        import subprocess

        exe = self._resolve_crisp_exe()
        api_src = "en" if src_code == "auto" else src_code
        cmd = [
            exe,
            "--backend",
            self.model,
            "-m",
            "auto",
            "--auto-download",
            "--text",
            text,
            "-sl",
            api_src.split("-")[0],
            "-tl",
            tgt_code.split("-")[0],
        ]
        if not self.use_gpu:
            cmd.append("--no-gpu")
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=self.timeout,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"CrispASR CLI 翻译失败 (code {proc.returncode}): {proc.stderr[-300:]}")
        return (proc.stdout or "").strip().splitlines()[-1].strip() if (proc.stdout or "").strip() else ""

    def translate_subtitle(self, subtitle_data: Union[str, ASRData]) -> ASRData:
        try:
            return super().translate_subtitle(subtitle_data)
        finally:
            self._stop_server()

    def stop(self):
        self._stop_server()
        super().stop()

    def _translate_chunk(self, subtitle_chunk: Dict[str, str]) -> Dict[str, str]:
        result: Dict[str, str] = {}
        src_code = self._lang_code(self.source_language, fallback="auto")
        tgt_code = self._lang_code(self.target_language, fallback="zh")

        for idx, text in subtitle_chunk.items():
            cache_params = {
                "model": self.model,
                "source_language": src_code,
                "target_language": tgt_code,
            }
            cache_result = self.cache_manager.get_translation(
                text, TranslatorType.CRISP_ASR.value, **cache_params
            )
            if cache_result:
                result[idx] = cache_result
                continue
            if not text.strip():
                result[idx] = text
                continue
            try:
                translated_text = self._call_translate_api(text, src_code, tgt_code)
            except Exception as srv_err:
                if self.model in self.LLM_TRANSLATE_MODELS:
                    raise
                logger.warning("CrispASR 翻译服务失败，回退 CLI --text: %s", srv_err)
                translated_text = self._translate_cli_fallback(text, src_code, tgt_code)
            result[idx] = translated_text
            try:
                self.cache_manager.set_translation(
                    text, translated_text, TranslatorType.CRISP_ASR.value, **cache_params
                )
            except Exception as cache_err:
                logger.warning(f"写入CrispASR翻译缓存失败 {idx}: {cache_err}")
        return result


class TranslatorFactory:
    """翻译器工厂类"""

    @staticmethod
    def create_translator(
        translator_type: TranslatorType,
        thread_num: int = 5,
        batch_num: int = 10,
        target_language: str = "Chinese",
        source_language: Optional[str] = None,
        model: str = "gpt-4o-mini",
        custom_prompt: str = "",
        temperature: float = 0.7,
        is_reflect: bool = False,
        update_callback: Optional[Callable] = None,
        llm_service: Optional[LLMServiceEnum] = None,
        crisp_asr_translate_model: str = "hy-mt2",
        crisp_asr_engine_flavor: str = "auto",
        crisp_asr_use_gpu: bool = True,
    ) -> BaseTranslator:
        """创建翻译器实例"""
        try:
            if translator_type == TranslatorType.OPENAI:
                return OpenAITranslator(
                    thread_num=thread_num,
                    batch_num=batch_num,
                    target_language=target_language,
                    model=model,
                    custom_prompt=custom_prompt,
                    is_reflect=is_reflect,
                    temperature=temperature,
                    update_callback=update_callback,
                    llm_service=llm_service,
                )
            elif translator_type == TranslatorType.GOOGLE:
                batch_num = 5
                return GoogleTranslator(
                    thread_num=thread_num,
                    batch_num=batch_num,
                    target_language=target_language,
                    update_callback=update_callback,
                )
            elif translator_type == TranslatorType.BING:
                batch_num = 10
                return BingTranslator(
                    thread_num=thread_num,
                    batch_num=batch_num,
                    target_language=target_language,
                    update_callback=update_callback,
                )
            elif translator_type == TranslatorType.DEEPLX:
                batch_num = 5
                return DeepLXTranslator(
                    thread_num=thread_num,
                    batch_num=batch_num,
                    target_language=target_language,
                    update_callback=update_callback,
                )
            elif translator_type == TranslatorType.SAKANA:
                thread_num = min(thread_num, 3)
                batch_num = 1
                return SakanaTranslator(
                    thread_num=thread_num,
                    batch_num=batch_num,
                    target_language=target_language,
                    source_language=source_language,
                    update_callback=update_callback,
                )
            elif translator_type == TranslatorType.CRISP_ASR:
                return CrispASRTranslator(
                    thread_num=1,
                    batch_num=1,
                    target_language=target_language,
                    source_language=source_language,
                    model=crisp_asr_translate_model,
                    engine_flavor=crisp_asr_engine_flavor,
                    use_gpu=crisp_asr_use_gpu,
                    update_callback=update_callback,
                )
            else:
                raise ValueError(f"不支持的翻译器类型：{translator_type}")
        except Exception as e:
            logger.error(f"创建翻译器失败：{str(e)}")
            raise
