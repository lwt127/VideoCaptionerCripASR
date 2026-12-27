import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from app.core.subtitle_processor.translate import OpenAITranslator


class OpenRouterBatchTranslationTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = TemporaryDirectory()
        self.translator = OpenAITranslator.__new__(OpenAITranslator)
        self.translator.model = "google/gemini-3.7-flash:batch"
        self.translator.base_url = "https://openrouter.ai/api/v1"
        self.translator.api_key = "test-key"
        self.translator.target_language = "Traditional Chinese"
        self.translator.custom_prompt = ""
        self.translator.is_reflect = False
        self.translator.temperature = 0.7
        self.translator.timeout = 60
        self.translator.is_running = True
        self.translator.update_callback = Mock()
        self.translator.batch_state_dir = Path(self.temp_dir.name)
        self.translator.cache_manager = Mock()
        self.translator.cache_manager.get_llm_result.return_value = None

    def tearDown(self):
        self.temp_dir.cleanup()

    @patch("app.core.subtitle_processor.translate.requests.get")
    @patch("app.core.subtitle_processor.translate.requests.post")
    @patch("app.core.subtitle_processor.translate.time.sleep")
    def test_submits_polls_and_merges_batch_results(
        self, mock_sleep, mock_post, mock_get
    ):
        created_response = Mock()
        created_response.json.return_value = {"id": "batch-123"}
        mock_post.return_value = created_response

        completed_response = Mock()
        completed_response.json.return_value = {
            "id": "batch-123",
            "status": "completed",
            "results": [
                {
                    "custom_id": "subtitle-chunk-0",
                    "response": {
                        "status_code": 200,
                        "request_id": "request-123",
                        "body": {
                            "choices": [
                                {"message": {"content": '{"1": "你好"}'}}
                            ]
                        }
                    },
                    "error": None,
                }
            ],
        }
        mock_get.return_value = completed_response

        result = self.translator._parallel_translate([{"1": "こんにちは"}])

        self.assertEqual(result, {"1": "你好"})
        submitted = mock_post.call_args.kwargs["json"]
        self.assertEqual(submitted["model"], "google/gemini-3.7-flash")
        self.assertEqual(
            submitted["requests"][0]["body"]["model"],
            "google/gemini-3.7-flash",
        )
        self.assertEqual(submitted["endpoint"], "/v1/chat/completions")
        self.translator.cache_manager.set_llm_result.assert_called_once()
        self.assertEqual(
            self.translator.cache_manager.set_llm_result.call_args.args[2],
            "google/gemini-3.7-flash:batch",
        )
        self.translator.update_callback.assert_called_once_with({"1": "你好"})
        mock_sleep.assert_not_called()

    @patch("app.core.subtitle_processor.translate.requests.get")
    @patch("app.core.subtitle_processor.translate.requests.post")
    @patch("app.core.subtitle_processor.translate.time.sleep")
    def test_retries_initial_batch_not_found(self, mock_sleep, mock_post, mock_get):
        created_response = Mock()
        created_response.json.return_value = {"id": "batch-123"}
        mock_post.return_value = created_response

        not_found_response = Mock(status_code=404)
        completed_response = Mock(status_code=200)
        completed_response.json.return_value = {
            "status": "completed",
            "results": [
                {
                    "custom_id": "subtitle-chunk-0",
                    "response": {
                        "status_code": 200,
                        "body": {
                            "choices": [
                                {"message": {"content": '{"1": "你好"}'}}
                            ]
                        },
                    },
                    "error": None,
                }
            ],
        }
        mock_get.side_effect = [not_found_response, completed_response]

        result = self.translator._parallel_translate([{"1": "こんにちは"}])

        self.assertEqual(result, {"1": "你好"})
        self.assertEqual(mock_get.call_count, 2)
        mock_sleep.assert_called_once_with(self.translator.BATCH_POLL_INTERVAL)

    def test_rejects_batch_models_outside_openrouter(self):
        self.translator.base_url = "https://example.com/v1"

        with self.assertRaisesRegex(ValueError, "OpenRouter"):
            self.translator._parallel_translate([{"1": "こんにちは"}])

    @patch("app.core.subtitle_processor.translate.requests.get")
    @patch("app.core.subtitle_processor.translate.requests.post")
    def test_resumes_persisted_batch_without_resubmitting(
        self, mock_post, mock_get
    ):
        created_response = Mock()
        created_response.json.return_value = {"id": "batch-resume"}
        mock_post.return_value = created_response

        completed_response = Mock(status_code=200)
        completed_response.json.return_value = {
            "status": "completed",
            "results": [
                {
                    "custom_id": "subtitle-chunk-0",
                    "response": {
                        "status_code": 200,
                        "body": {
                            "choices": [
                                {"message": {"content": '{"1": "你好"}'}}
                            ]
                        },
                    },
                    "error": None,
                }
            ],
        }
        mock_get.side_effect = [ConnectionError("connection lost"), completed_response]

        chunks = [{"1": "こんにちは"}]
        with self.assertRaises(ConnectionError):
            self.translator._parallel_translate(chunks)

        state_files = list(self.translator.batch_state_dir.glob("*.json"))
        self.assertEqual(len(state_files), 1)
        self.assertIn("batch-resume", state_files[0].read_text(encoding="utf-8"))

        resumed_translator = OpenAITranslator.__new__(OpenAITranslator)
        resumed_translator.__dict__.update(self.translator.__dict__)
        result = resumed_translator._parallel_translate(chunks)

        self.assertEqual(result, {"1": "你好"})
        self.assertEqual(mock_post.call_count, 1)
        self.assertEqual(list(self.translator.batch_state_dir.glob("*.json")), [])


if __name__ == "__main__":
    unittest.main()