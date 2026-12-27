import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app.core.entities import LLMServiceEnum
from app.core.subtitle_processor.llm_client import (
    CopilotChatCompletions,
    CopilotClientAdapter,
    create_llm_client,
)


class CopilotLLMClientTest(unittest.TestCase):
    def test_selects_copilot_without_api_credentials(self):
        client = create_llm_client(LLMServiceEnum.GITHUB_COPILOT)

        self.assertIsInstance(client, CopilotClientAdapter)

    @patch("app.core.subtitle_processor.llm_client.get_copilot_bridge")
    def test_converts_messages_and_returns_openai_compatible_response(
        self, mock_get_bridge
    ):
        bridge = Mock()
        bridge.complete.return_value = '{"1": "你好"}'
        mock_get_bridge.return_value = bridge

        response = CopilotChatCompletions().create(
            model="gemini-3.7-flash",
            messages=[
                {"role": "system", "content": "Translate to Chinese."},
                {"role": "user", "content": {"1": "こんにちは"}},
            ],
            temperature=0.7,
            timeout=45,
        )

        bridge.complete.assert_called_once_with(
            "gemini-3.7-flash",
            "Translate to Chinese.",
            '{"1": "こんにちは"}',
            45,
        )
        self.assertEqual(response.choices[0].message.content, '{"1": "你好"}')

    @patch("app.core.subtitle_processor.llm_client.get_copilot_bridge")
    def test_rejects_batch_model_before_starting_copilot(self, mock_get_bridge):
        with self.assertRaisesRegex(ValueError, "batch"):
            CopilotChatCompletions().create(
                model="gemini-3.7-flash:batch",
                messages=[{"role": "user", "content": "hello"}],
            )

        mock_get_bridge.assert_not_called()

    @patch("app.core.subtitle_processor.llm_client.OpenAI")
    def test_keeps_openai_compatible_services_unchanged(self, mock_openai):
        expected_client = SimpleNamespace()
        mock_openai.return_value = expected_client

        client = create_llm_client(
            LLMServiceEnum.OPENAI, "https://openrouter.ai/api/v1", "test-key"
        )

        self.assertIs(client, expected_client)
        mock_openai.assert_called_once_with(
            base_url="https://openrouter.ai/api/v1", api_key="test-key"
        )


if __name__ == "__main__":
    unittest.main()