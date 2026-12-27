"""Offline unit tests for CrispASR v0.8.61 features integrated into VideoCaptioner."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtWidgets import QApplication

from app.common.config import cfg
from app.core.bk_asr.asr_data import ASRData
from app.core.bk_asr.crisp_asr import CrispASR
from app.core.bk_asr.crisp_asr_catalog import (
    _NATIVE_LID_BACKENDS,
    needs_lid_pre_step,
    supports_auto_lid,
)
from app.core.bk_asr.crisp_asr_licenses import acceptance_key, model_license
from app.core.entities import TranscribeConfig, TranscribeModelEnum
from app.core.subtitle_processor.translate import (
    CrispASRTranslator,
    TranslatorFactory,
    TranslatorType,
)


class NativeLidMatrixTests(unittest.TestCase):
    def test_v0861_native_lid_backends(self):
        for name in (
            "whisper", "sensevoice", "cohere_v2", "qwen3", "qwen3-1.7b",
            "mega-asr", "mimo-asr", "hojo-asr", "index-echo", "raon-speech",
        ):
            self.assertIn(name, _NATIVE_LID_BACKENDS)

    def test_multilang_native_lid_returns_true_and_skips_prestep(self):
        for backend, model in (
            ("cohere_v2", "cohere_v2::cohere-transcribe-2-q4_k.gguf"),
            ("qwen3", "qwen3::auto"),
            ("mega-asr", "mega-asr::auto"),
            ("hojo-asr", "hojo-asr::auto"),
        ):
            with self.subTest(backend=backend, model=model):
                self.assertTrue(supports_auto_lid(backend, model))
                self.assertFalse(needs_lid_pre_step(backend, model))

    def test_single_language_models_never_report_auto_lid(self):
        for backend, model in (
            ("whisper", "whisper::kotoba-whisper-v2.2-ggml-q8_0.bin"),
            ("haas", "haas::auto"),
            ("qwen3", "qwen3::qwen3-ja-anime"),
            ("mimo-asr", "mimo-asr::auto"),
        ):
            with self.subTest(backend=backend, model=model):
                self.assertFalse(supports_auto_lid(backend, model))


class CommandGenerationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.audio = Path(self.temp.name) / "test.wav"
        self.audio.touch()
        self.model_patch = patch("app.core.bk_asr.crisp_asr.MODEL_PATH", Path(self.temp.name))
        self.model_patch.start()
        self.addCleanup(self.model_patch.stop)

    def test_cohere_v2_hf_repo_transcript_mode_and_hotwords(self):
        asr = CrispASR(
            str(self.audio),
            language="ja",
            backend="cohere_v2",
            model="cohere-transcribe-2-q4_k.gguf",
            hotwords="Alice,Bob",
            hotwords_boost=2.0,
            transcript_mode="clean",
            no_speaker_labels=True,
            frequency_penalty=0.2,
            chunk_seconds=45,
        )
        cmd = asr._build_command(self.audio, self.audio.with_suffix(""))
        self.assertEqual(cmd[cmd.index("--hf-repo") + 1], "cstr/cohere-transcribe-2.0-GGUF")
        self.assertEqual(cmd[cmd.index("--hf-file") + 1], "cohere-transcribe-2-q4_k.gguf")
        self.assertEqual(cmd[cmd.index("--transcript-mode") + 1], "clean")
        self.assertEqual(cmd[cmd.index("--hotwords") + 1], "Alice,Bob")
        self.assertEqual(cmd[cmd.index("--hotwords-boost") + 1], "2")
        self.assertIn("--no-speaker-labels", cmd)
        self.assertEqual(cmd[cmd.index("--frequency-penalty") + 1], "0.2")
        self.assertEqual(cmd[cmd.index("--chunk-seconds") + 1], "45")

    def test_qwen3_routes_hotwords_to_context(self):
        asr = CrispASR(
            str(self.audio),
            language="ja",
            backend="qwen3",
            model="auto",
            hotwords="东京,大阪",
            hotwords_boost=3.0,
        )
        cmd = asr._build_command(self.audio, self.audio.with_suffix(""))
        self.assertEqual(cmd[cmd.index("--context") + 1], "东京,大阪")
        self.assertNotIn("--hotwords", cmd)
        self.assertNotIn("--hotwords-boost", cmd)

    def test_oruk_fourier_and_mtsidon_require_license(self):
        with self.assertRaises(ValueError):
            CrispASR(str(self.audio), backend="oruk-fourier-2b", model="auto")
        with self.assertRaises(ValueError):
            CrispASR(str(self.audio), backend="whisper", model="auto", separation_backend="mtsidon")

        lic = model_license("mtsidon")
        key = acceptance_key("mtsidon", "auto", lic)
        asr = CrispASR(
            str(self.audio),
            backend="whisper",
            model="auto",
            separation_backend="mtsidon",
            license_acceptances=(key,),
        )
        sep_cmd = asr._build_separation_command(self.audio, Path(self.temp.name) / "sep")
        self.assertEqual(sep_cmd[sep_cmd.index("--backend") + 1], "mtsidon")
        self.assertIn("--separate", sep_cmd)
        self.assertNotIn("--stems", sep_cmd)
        self.assertEqual(sep_cmd[sep_cmd.index("--accept-license") + 1], "cc-by-nc-4.0")

    def test_voice_isolator_and_roformer_stem_selection(self):
        for sep, stem in (("voice-isolator", "voice"), ("mini-bs-roformer", "vocals")):
            asr = CrispASR(str(self.audio), backend="whisper", model="auto", separation_backend=sep)
            cmd = asr._build_separation_command(self.audio, Path(self.temp.name) / "sep")
            self.assertEqual(cmd[cmd.index("--stems") + 1], stem)

    def test_multispeaker_separation_merges_and_respects_no_speaker_labels(self):
        t1 = Path(self.temp.name) / "spk1.wav"
        t2 = Path(self.temp.name) / "spk2.wav"
        t1.touch()
        t2.touch()
        srt1 = "1\n00:00:01,000 --> 00:00:02,000\nhello\n"
        srt2 = "1\n00:00:00,500 --> 00:00:01,500\nhi\n"

        lic = model_license("mtsidon")
        key = acceptance_key("mtsidon", "auto", lic)
        asr = CrispASR(
            str(self.audio),
            backend="whisper",
            model="auto",
            separation_backend="mtsidon",
            no_speaker_labels=False,
            license_acceptances=(key,),
        )
        with patch.object(asr, "_ensure_engine"), \
             patch.object(asr, "get_audio_duration", return_value=10), \
             patch.object(asr, "_separate_audio", return_value=[t1, t2]), \
             patch.object(asr, "_transcribe_wav_to_srt", side_effect=[srt1, srt2]):
            merged = ASRData.from_srt(asr._run())
        self.assertEqual([s.text for s in merged.segments], ["(speaker 2) hi", "(speaker 1) hello"])

    def test_separate_audio_invokes_ffmpeg_resample(self):
        work = Path(self.temp.name) / "work"
        work.mkdir()
        asr = CrispASR(str(self.audio), backend="whisper", model="auto", separation_backend="voice-isolator")

        def fake_run(cmd, **_kwargs):
            if "--separate" in cmd:
                out_dir = Path(cmd[cmd.index("--sep-output-dir") + 1])
                (out_dir / "test_voice.wav").touch()
            else:
                Path(cmd[-1]).touch()
            return subprocess.CompletedProcess(cmd, 0, "", "")

        with patch("app.core.bk_asr.crisp_asr.subprocess.run", side_effect=fake_run) as run_mock:
            tracks = asr._separate_audio(self.audio, work, lambda *_: None)
        self.assertEqual(len(tracks), 1)
        self.assertTrue(tracks[0].is_file())
        self.assertEqual(run_mock.call_count, 2)


class CrispASRTranslatorTests(unittest.TestCase):
    def test_factory_creates_crisp_asr_translator(self):
        tr = TranslatorFactory.create_translator(
            TranslatorType.CRISP_ASR,
            target_language="繁体中文",
            source_language="日本語",
            crisp_asr_translate_model="hy-mt2",
            crisp_asr_engine_flavor="cuda13",
            crisp_asr_use_gpu=True,
        )
        try:
            self.assertIsInstance(tr, CrispASRTranslator)
            self.assertEqual(tr.model, "hy-mt2")
            self.assertEqual(tr._lang_code("繁体中文"), "zh-TW")
            self.assertEqual(tr._lang_code("日本語"), "ja")
        finally:
            tr.stop()

    def test_hy_mt2_and_index_translate_prompts_and_server_cleanup(self):
        tr = CrispASRTranslator(
            target_language="简体中文",
            source_language="日本語",
            model="hy-mt2",
        )
        try:
            self.assertIn("Simplified Chinese", tr._build_llm_prompt("こんにちは", "ja", "zh"))
            tr.model = "index-translate"
            p = tr._build_llm_prompt("こんにちは", "ja", "zh")
            self.assertIn("日语", p)
            self.assertIn("简体中文", p)

            fake_resp = MagicMock()
            fake_resp.json.return_value = {"choices": [{"message": {"content": "你好"}}]}
            fake_resp.raise_for_status.return_value = None
            with patch.object(tr, "_ensure_server", return_value="http://127.0.0.1:9999"), \
                 patch.object(tr, "_stop_server") as stop_mock, \
                 patch("app.core.subtitle_processor.translate.requests.post", return_value=fake_resp) as post_mock, \
                 patch.object(tr.cache_manager, "get_translation", return_value=None), \
                 patch.object(tr.cache_manager, "set_translation"):
                asr = ASRData.from_srt("1\n00:00:00,000 --> 00:00:01,000\nこんにちは\n")
                out = tr.translate_subtitle(asr)
            self.assertEqual(out.segments[0].translated_text, "你好")
            self.assertTrue(post_mock.call_args.args[0].endswith("/v1/chat/completions"))
            stop_mock.assert_called()
        finally:
            tr.stop()

    def test_m2m100_uses_v1_translate_and_caches(self):
        tr = CrispASRTranslator(target_language="英语", source_language="日本語", model="m2m100")
        try:
            fake_resp = MagicMock()
            fake_resp.json.return_value = {"text": "Hello"}
            fake_resp.raise_for_status.return_value = None
            with patch.object(tr, "_ensure_server", return_value="http://127.0.0.1:9999"), \
                 patch("app.core.subtitle_processor.translate.requests.post", return_value=fake_resp) as post_mock, \
                 patch.object(tr.cache_manager, "get_translation", return_value=None), \
                 patch.object(tr.cache_manager, "set_translation") as cache_set:
                res = tr._translate_chunk({"1": "こんにちは"})
            self.assertEqual(res, {"1": "Hello"})
            self.assertTrue(post_mock.call_args.args[0].endswith("/v1/translate"))
            cache_set.assert_called_once()
        finally:
            tr.stop()


class WidgetSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_setting_widget_instantiates_with_new_cards(self):
        from app.components.CrispASRSettingWidget import CrispASRSettingWidget

        with patch.object(cfg, "save"):
            widget = CrispASRSettingWidget()
            try:
                for attr in (
                    "separation_card",
                    "transcript_mode_card",
                    "hotwords_card",
                    "hotwords_boost_card",
                    "no_speaker_labels_card",
                    "freq_penalty_card",
                    "chunk_seconds_card",
                ):
                    self.assertTrue(hasattr(widget, attr), attr)
            finally:
                widget.deleteLater()


if __name__ == "__main__":
    unittest.main()
