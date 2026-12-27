from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from app.common.config import cfg
from app.core.entities import LLMServiceEnum
from app.core.subtitle_processor import llm_client
from app.core.subtitle_processor.llm_client import (
    _AGY_AGENT_NAME,
    AntigravityChatCompletions,
    AntigravityClientAdapter,
    _cleanup_agy_conversation,
    _ensure_agy_workspace,
    create_llm_client,
    find_agy_executable,
    list_antigravity_models,
    test_antigravity,
)
from app.core.task_factory import TaskFactory


class AntigravityLLMClientTest(unittest.TestCase):
    def test_selects_antigravity_without_api_credentials(self):
        client = create_llm_client(LLMServiceEnum.ANTIGRAVITY)
        self.assertIsInstance(client, AntigravityClientAdapter)

    @patch("app.core.subtitle_processor.llm_client.run_antigravity_completion")
    def test_converts_messages_and_returns_openai_compatible_response(
        self, mock_run_completion
    ):
        mock_run_completion.return_value = '{"1": "你好"}'

        response = AntigravityChatCompletions().create(
            model="gemini-3.8-flash-high",
            messages=[
                {"role": "system", "content": "Translate to Chinese."},
                {"role": "user", "content": {"1": "こんにちは"}},
            ],
            temperature=0.7,
            timeout=45,
        )

        mock_run_completion.assert_called_once_with(
            model="gemini-3.8-flash-high",
            prompt=(
                "<SYSTEM_INSTRUCTIONS>\nTranslate to Chinese.\n</SYSTEM_INSTRUCTIONS>\n\n"
                '<USER_INPUT>\n{"1": "こんにちは"}\n</USER_INPUT>'
            ),
            timeout=45,
        )
        self.assertEqual(response.choices[0].message.content, '{"1": "你好"}')

    @patch("app.core.subtitle_processor.llm_client.run_antigravity_completion")
    def test_preserves_multi_turn_assistant_messages(self, mock_run_completion):
        mock_run_completion.return_value = '{"1": "大家好"}'

        AntigravityChatCompletions().create(
            model="auto",
            messages=[
                {"role": "system", "content": "Reflect and improve translation."},
                {"role": "user", "content": "Hello everyone"},
                {"role": "assistant", "content": "大家你好"},
                {"role": "user", "content": "Make it more natural."},
            ],
            timeout=30,
        )

        called_prompt = mock_run_completion.call_args.kwargs["prompt"]
        self.assertIn("[USER]\nHello everyone", called_prompt)
        self.assertIn("[ASSISTANT]\n大家你好", called_prompt)
        self.assertIn("[USER]\nMake it more natural.", called_prompt)

    def test_rejects_batch_model(self):
        with self.assertRaisesRegex(ValueError, "batch"):
            AntigravityChatCompletions().create(
                model="gemini-3.8-flash-high:batch",
                messages=[{"role": "user", "content": "hello"}],
            )

    def test_ensures_isolated_workspace_and_custom_agent(self):
        ws = Path(_ensure_agy_workspace())
        agent_md = ws / ".agents" / "agents" / _AGY_AGENT_NAME / "agent.md"
        self.assertTrue(agent_md.is_file())
        content = agent_md.read_text(encoding="utf-8")
        self.assertIn("enable_write_tools: false", content)
        self.assertIn("enable_mcp_tools: false", content)
        self.assertIn("enable_subagent_tools: false", content)

    def test_cleanup_agy_conversation_removes_brain_folder_safely(self):
        fake_id = "unit-test-temp-conv-999999"
        brain_dir = Path.home() / ".gemini" / "antigravity" / "brain" / fake_id
        brain_dir.mkdir(parents=True, exist_ok=True)
        (brain_dir / "dummy.txt").write_text("temp", encoding="utf-8")
        self.assertTrue(brain_dir.is_dir())

        _cleanup_agy_conversation(fake_id)
        self.assertFalse(brain_dir.exists())

    def test_find_agy_executable_finds_binary(self):
        binary_path = find_agy_executable()
        self.assertTrue(binary_path.lower().endswith(("agy.exe", "agy")))

    def test_task_factory_configures_antigravity(self):
        prev_service = cfg.llm_service.value
        prev_model = cfg.antigravity_model.value
        try:
            cfg.llm_service.value = LLMServiceEnum.ANTIGRAVITY
            cfg.antigravity_model.value = "gemini-3.8-flash-high"
            task = TaskFactory.create_subtitle_task("test.srt")
            config = task.subtitle_config
            self.assertEqual(config.llm_service, LLMServiceEnum.ANTIGRAVITY)
            self.assertIsNone(config.base_url)
            self.assertIsNone(config.api_key)
            self.assertEqual(config.llm_model, "gemini-3.8-flash-high")
        finally:
            cfg.llm_service.value = prev_service
            cfg.antigravity_model.value = prev_model

    def test_list_antigravity_models_uses_extended_timeout(self):
        prev_cache = llm_client._agy_models_cache
        try:
            llm_client._agy_models_cache = (0.0, [])
            models_proc = MagicMock(
                returncode=0,
                stdout="Fetching available models...\ngemini-helium-low\tGemini Helium (Low)\ngemini-helium-medium\tGemini Helium (Medium)\n",
                stderr="",
            )
            with patch("app.core.subtitle_processor.llm_client.find_agy_executable", return_value="agy.exe"), \
                 patch("app.core.subtitle_processor.llm_client.subprocess.run", return_value=models_proc) as mock_run:
                models = list_antigravity_models(use_cache=False)
            self.assertEqual(models, ["auto", "gemini-helium-low", "gemini-helium-medium"])
            mock_run.assert_called_once()
            self.assertEqual(mock_run.call_args.args[0], ["agy.exe", "models"])
            self.assertGreaterEqual(mock_run.call_args.kwargs["timeout"], 90)
        finally:
            llm_client._agy_models_cache = prev_cache

    def test_live_list_models_and_completion(self):
        models = list_antigravity_models(use_cache=False)
        self.assertIn("auto", models)
        self.assertTrue(len(models) > 1)

        is_success, msg, available_models = test_antigravity("gemini-helium-medium", use_cache=True)
        self.assertTrue(is_success, f"Antigravity connection test failed: {msg}")
        self.assertIn("auto", available_models)

        target_model = "gemini-helium-low" if "gemini-helium-low" in available_models else "auto"
        resp = AntigravityChatCompletions().create(
            model=target_model,
            messages=[
                {"role": "system", "content": "Output only the exact word PONG."},
                {"role": "user", "content": "PING"},
            ],
            timeout=90,
        )
        self.assertIn("PONG", resp.choices[0].message.content.upper())


if __name__ == "__main__":
    unittest.main()
