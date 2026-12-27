import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import requests
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

from app.core.storage.cache_manager import CacheManager
from app.core.subtitle_processor.llm_client import GeminiChatCompletions, test_gemini
from app.core.subtitle_processor.translate import BaseTranslator, OpenAITranslator


def _make_response(text_content: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text_content))]
    )


def _make_http_response(status_code: int, body: dict, headers: dict | None = None):
    resp = MagicMock()
    resp.status_code = status_code
    resp.headers = headers or {}
    resp.text = str(body)
    resp.json.return_value = body
    return resp


class _StubTranslator(BaseTranslator):
    def __init__(self, fail_keys: set[str]):
        self.fail_keys = fail_keys
        with patch("app.core.subtitle_processor.translate.CacheManager"):
            super().__init__(thread_num=2, batch_num=1, retry_times=1, timeout=5)

    def _translate_chunk(self, subtitle_chunk):
        key = next(iter(subtitle_chunk))
        if key in self.fail_keys:
            raise RuntimeError(f"boom {key}")
        return {k: f"ok:{v}" for k, v in subtitle_chunk.items()}


class TranslationResilienceTest(unittest.TestCase):
    def test_concurrent_sqlite_cache_writes_use_wal_without_lock_errors(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            managers = [CacheManager(tmpdir) for _ in range(4)]
            try:
                with managers[0].db_manager.get_session() as session:
                    mode = session.execute(text("PRAGMA journal_mode")).scalar()
                self.assertEqual(str(mode).lower(), "wal")

                errors = []
                lock = threading.Lock()

                def worker(idx: int):
                    cm = managers[idx % len(managers)]
                    try:
                        for j in range(15):
                            prompt = f"prompt-{idx}-{j}"
                            expected = f"result-{idx}-{j}"
                            cm.set_llm_result(prompt, expected, "gemini-4-hydrogen", temperature=0.7)
                            got = cm.get_llm_result(prompt, "gemini-4-hydrogen", temperature=0.7)
                            if got != expected:
                                raise AssertionError(f"Mismatch: {got!r} != {expected!r}")
                    except Exception as exc:
                        with lock:
                            errors.append(exc)

                with ThreadPoolExecutor(max_workers=16) as pool:
                    futures = [pool.submit(worker, i) for i in range(16)]
                    for f in futures:
                        f.result()

                self.assertEqual(errors, [])
            finally:
                for cm in managers:
                    cm.db_manager.close()

    @patch("app.core.subtitle_processor.llm_client.time.sleep")
    def test_gemini_retries_on_429_and_timeout_and_fails_fast_on_400(self, mock_sleep):
        client = GeminiChatCompletions("https://example.invalid/v1", "fake-key")
        session = MagicMock()
        ok_resp = _make_http_response(
            200,
            {"candidates": [{"content": {"parts": [{"text": "你好"}]}}]},
        )
        rate_limited = _make_http_response(
            429,
            {"error": {"code": 429, "message": "Resource exhausted"}},
            headers={"Retry-After": "1.5"},
        )
        bad_req = _make_http_response(
            400,
            {"error": {"code": 400, "message": "Invalid argument"}},
        )

        # Retry on 429 (with Retry-After) then ReadTimeout then succeed
        session.post.side_effect = [
            rate_limited,
            requests.exceptions.ReadTimeout("read timed out"),
            ok_resp,
        ]
        with patch.object(client, "_get_session", return_value=session):
            res = client.create(
                model="gemini-4-hydrogen-medium",
                messages=[{"role": "user", "content": "こんにちは"}],
                max_retries=3,
            )
        self.assertEqual(res.choices[0].message.content, "你好")
        self.assertEqual(session.post.call_count, 3)
        self.assertEqual(mock_sleep.call_args_list[0].args[0], 1.5)

        # Non-retryable 400 fails immediately without sleeping
        session.reset_mock()
        mock_sleep.reset_mock()
        session.post.side_effect = [bad_req]
        with patch.object(client, "_get_session", return_value=session):
            with self.assertRaisesRegex(RuntimeError, "HTTP 400"):
                client.create(
                    model="gemini-4-hydrogen",
                    messages=[{"role": "user", "content": "hi"}],
                    max_retries=3,
                )
        self.assertEqual(session.post.call_count, 1)
        mock_sleep.assert_not_called()

    @patch("app.core.subtitle_processor.llm_client.create_llm_client")
    def test_test_gemini_disables_retries(self, mock_create_client):
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _make_response("ok")
        mock_create_client.return_value = mock_client

        ok, msg, _ = test_gemini("https://example.invalid/v1", "key", "gemini-4-hydrogen")
        self.assertTrue(ok)
        self.assertEqual(msg, "ok")
        self.assertEqual(
            mock_client.chat.completions.create.call_args.kwargs.get("max_retries"),
            0,
        )

    @patch("app.core.subtitle_processor.translate.time.sleep")
    @patch("app.core.subtitle_processor.translate.CacheManager")
    @patch("app.core.subtitle_processor.translate.create_llm_client")
    def test_single_translate_retries_transient_errors(
        self, mock_create_client, mock_cache_cls, mock_sleep
    ):
        mock_cache = mock_cache_cls.return_value
        mock_cache.get_llm_result.return_value = None
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = [
            RuntimeError("temporary 429"),
            RuntimeError("temporary timeout"),
            _make_response("中文結果"),
        ]
        mock_create_client.return_value = mock_client

        translator = OpenAITranslator(model="gemini-4-hydrogen", is_reflect=False)
        try:
            out = translator._translate_chunk_single({"1": "こんにちは"})
            self.assertEqual(out, {"1": "中文結果"})
            self.assertEqual(mock_client.chat.completions.create.call_count, 3)
            self.assertEqual(mock_sleep.call_count, 2)
        finally:
            translator.stop()

    @patch("app.core.subtitle_processor.translate.CacheManager")
    @patch("app.core.subtitle_processor.translate.create_llm_client")
    def test_cache_write_lock_error_preserves_valid_translations(
        self, mock_create_client, mock_cache_cls
    ):
        mock_cache = mock_cache_cls.return_value
        mock_cache.get_llm_result.return_value = None
        mock_cache.set_llm_result.side_effect = OperationalError(
            "INSERT INTO llm_cache", {}, Exception("database is locked")
        )
        mock_client = MagicMock()
        mock_create_client.return_value = mock_client

        translator = OpenAITranslator(model="gemini-4-hydrogen", is_reflect=False)
        try:
            # Batch path
            mock_client.chat.completions.create.return_value = _make_response(
                '{"1": "早安", "2": "晚安"}'
            )
            batch_out = translator._translate_chunk({"1": "おはよう", "2": "おやすみ"})
            self.assertEqual(batch_out, {"1": "早安", "2": "晚安"})
            self.assertEqual(mock_client.chat.completions.create.call_count, 1)

            # Single-line path
            mock_client.chat.completions.create.return_value = _make_response("沒關係")
            single_out = translator._translate_chunk_single({"3": "大丈夫"})
            self.assertEqual(single_out, {"3": "沒關係"})
        finally:
            translator.stop()

    def test_parallel_translate_marks_failed_chunk_not_last_chunk(self):
        translator = _StubTranslator(fail_keys={"1"})
        try:
            chunks = [{"1": "one"}, {"2": "two"}, {"3": "three"}]
            out = translator._parallel_translate(chunks)
            self.assertEqual(out["1"], "one||ERROR")
            self.assertEqual(out["2"], "ok:two")
            self.assertEqual(out["3"], "ok:three")
        finally:
            translator.stop()


if __name__ == "__main__":
    unittest.main()
