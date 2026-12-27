import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from app.core.subtitle_processor.optimize import SubtitleOptimizer


class OpenRouterBatchOptimizationTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = TemporaryDirectory()
        self.optimizer = SubtitleOptimizer.__new__(SubtitleOptimizer)
        self.optimizer.model = "google/gemini-3.7-flash:batch"
        self.optimizer.base_url = "https://openrouter.ai/api/v1"
        self.optimizer.api_key = "test-key"
        self.optimizer.custom_prompt = ""
        self.optimizer.temperature = 0.7
        self.optimizer.timeout = 60
        self.optimizer.is_running = True
        self.optimizer.update_callback = Mock()
        self.optimizer.batch_state_dir = Path(self.temp_dir.name)
        self.optimizer.cache_manager = Mock()
        self.optimizer.cache_manager.get_llm_result.return_value = None

    def tearDown(self):
        self.temp_dir.cleanup()

    @patch("app.core.subtitle_processor.openrouter_batch.requests.get")
    @patch("app.core.subtitle_processor.openrouter_batch.requests.post")
    @patch.object(
        SubtitleOptimizer,
        "_repair_subtitle",
        return_value={"1": "Corrected subtitle"},
    )
    def test_submits_and_applies_batch_optimization(
        self, mock_repair, mock_post, mock_get
    ):
        created_response = Mock()
        created_response.json.return_value = {"id": "batch-optimize"}
        mock_post.return_value = created_response

        completed_response = Mock(status_code=200)
        completed_response.json.return_value = {
            "status": "completed",
            "results": [
                {
                    "custom_id": "optimizer-chunk-0",
                    "response": {
                        "status_code": 200,
                        "body": {
                            "choices": [
                                {
                                    "message": {
                                        "content": '{"1": "Corrected subtitle"}'
                                    }
                                }
                            ]
                        },
                    },
                    "error": None,
                }
            ],
        }
        mock_get.return_value = completed_response

        result = self.optimizer._parallel_optimize([{"1": "Corect subtitle"}])

        self.assertEqual(result, {"1": "Corrected subtitle"})
        submitted = mock_post.call_args.kwargs["json"]
        self.assertEqual(submitted["model"], "google/gemini-3.7-flash")
        self.assertEqual(
            submitted["requests"][0]["body"]["model"],
            "google/gemini-3.7-flash",
        )
        mock_repair.assert_called_once()
        self.optimizer.cache_manager.set_llm_result.assert_called_once()
        self.optimizer.update_callback.assert_called_once_with(
            {"1": "Corrected subtitle"}
        )
        self.assertEqual(list(self.optimizer.batch_state_dir.glob("*.json")), [])

    @patch("app.core.subtitle_processor.openrouter_batch.requests.get")
    @patch("app.core.subtitle_processor.openrouter_batch.requests.post")
    @patch.object(
        SubtitleOptimizer,
        "_repair_subtitle",
        return_value={"1": "Corrected subtitle"},
    )
    def test_resumes_persisted_optimization_batch(
        self, mock_repair, mock_post, mock_get
    ):
        created_response = Mock()
        created_response.json.return_value = {"id": "batch-optimize-resume"}
        mock_post.return_value = created_response

        completed_response = Mock(status_code=200)
        completed_response.json.return_value = {
            "status": "completed",
            "results": [
                {
                    "custom_id": "optimizer-chunk-0",
                    "response": {
                        "status_code": 200,
                        "body": {
                            "choices": [
                                {
                                    "message": {
                                        "content": '{"1": "Corrected subtitle"}'
                                    }
                                }
                            ]
                        },
                    },
                    "error": None,
                }
            ],
        }
        mock_get.side_effect = [ConnectionError("connection lost"), completed_response]

        chunks = [{"1": "Corect subtitle"}]
        first_result = self.optimizer._parallel_optimize(chunks)
        self.assertEqual(first_result, chunks[0])
        self.assertEqual(len(list(self.optimizer.batch_state_dir.glob("*.json"))), 1)

        resumed_optimizer = SubtitleOptimizer.__new__(SubtitleOptimizer)
        resumed_optimizer.__dict__.update(self.optimizer.__dict__)
        resumed_result = resumed_optimizer._parallel_optimize(chunks)

        self.assertEqual(resumed_result, {"1": "Corrected subtitle"})
        self.assertEqual(mock_post.call_count, 1)
        mock_repair.assert_called_once()
        self.assertEqual(list(self.optimizer.batch_state_dir.glob("*.json")), [])


if __name__ == "__main__":
    unittest.main()