"""Offline unit tests for the dedicated Japanese JAV mode."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtWidgets import QApplication

from app.common.config import cfg
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.bk_asr.crisp_asr import CrispASR
from app.core.bk_asr.jav_subtitle_planner import (
    build_jav_translation_prompt,
    extract_speaker_and_text,
    filter_vocalisation_cues,
    plan_jav_asr_data,
)
from app.core.entities import (
    TranscribeConfig,
    TranscribeLanguageEnum,
    TranscribeModelEnum,
)
from app.core.task_factory import TaskFactory


class SpeakerPrefixAndMakeSegmentsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.audio = Path(self.temp.name) / "test.wav"
        self.audio.touch()

    def test_make_segments_preserves_speaker_prefixes_and_drops_pure_tags(self):
        asr = CrispASR(str(self.audio), language="ja")
        srt = "\n".join(
            [
                "1",
                "00:00:00,000 --> 00:00:01,500",
                "(Speaker 1) こんにちは。",
                "",
                "2",
                "00:00:01,600 --> 00:00:02,200",
                "[音楽]",
                "",
                "3",
                "00:00:02,300 --> 00:00:03,000",
                "[S02] はい、わかりました。",
                "",
                "4",
                "00:00:03,100 --> 00:00:03,800",
                "（拍手）",
                "",
                "5",
                "00:00:03,900 --> 00:00:04,500",
                "【効果音】",
                "",
            ]
        )
        segs = asr._make_segments(srt)
        self.assertEqual(
            [s.text for s in segs],
            ["(Speaker 1) こんにちは。", "[S02] はい、わかりました。"],
        )

    def test_extract_speaker_and_text(self):
        self.assertEqual(extract_speaker_and_text("(Speaker 1) ねえ"), ("Speaker 1", "ねえ"))
        self.assertEqual(extract_speaker_and_text("(speaker 2) うん"), ("Speaker 2", "うん"))
        self.assertEqual(extract_speaker_and_text("[S03] はい"), ("Speaker 3", "はい"))
        self.assertEqual(extract_speaker_and_text("普通の日文"), ("", "普通の日文"))


class JavPlannerAndFilterTests(unittest.TestCase):
    def test_sentence_and_clause_splitting_with_bracket_guard_and_gaps(self):
        raw = ASRData(
            [
                ASRDataSeg(
                    "(Speaker 1) 「本当に？大丈夫。」って聞いたけど、今日はすごく疲れたからそろそろ休みたいんだけどいいかな。わかった！",
                    0,
                    9000,
                )
            ]
        )
        out = plan_jav_asr_data(raw, filter_vocalisations=False)
        texts = [s.text for s in out.segments]
        self.assertTrue(len(texts) >= 3, texts)
        # Bracketed "本当に？大丈夫。" must not be broken apart
        self.assertIn("「本当に？大丈夫。」", texts[0])
        # Final short sentence preserved separately
        self.assertEqual(texts[-1], "わかった！")
        # Non-overlapping monotonic timeline with gap
        for prev, nxt in zip(out.segments, out.segments[1:]):
            self.assertLess(prev.start_time, prev.end_time)
            self.assertLessEqual(prev.end_time + 80, nxt.start_time)

    def test_simultaneous_dual_speaker_merge(self):
        raw = ASRData(
            [
                ASRDataSeg("(Speaker 1) ねえ、聞いてる？", 1000, 2600),
                ASRDataSeg("(Speaker 2) うん、聞いてるよ。", 1080, 2700),
            ]
        )
        out = plan_jav_asr_data(raw, filter_vocalisations=False)
        self.assertEqual(len(out.segments), 1)
        self.assertEqual(out.segments[0].text, "— ねえ、聞いてる？\n— うん、聞いてるよ。")

    def test_vocalisation_filter_drops_spam_and_protects_real_dialogue(self):
        cues = [
            {"start": 0.0, "end": 0.5, "speaker": "Speaker 1", "text": "あぁ"},
            {"start": 1.0, "end": 1.5, "speaker": "Speaker 1", "text": "んっ"},
            {"start": 2.0, "end": 2.5, "speaker": "Speaker 1", "text": "はぁ"},
            {"start": 4.0, "end": 5.0, "speaker": "Speaker 1", "text": "え？"},
            {"start": 5.2, "end": 6.0, "speaker": "Speaker 2", "text": "あはは"},
            {"start": 6.2, "end": 7.0, "speaker": "Speaker 1", "text": "いいですか？"},
            {"start": 7.5, "end": 8.0, "speaker": "Speaker 2", "text": "うん"},
            {"start": 9.0, "end": 10.0, "speaker": "Speaker 1", "text": "イッちゃう"},
            {"start": 10.5, "end": 11.2, "speaker": "Speaker 2", "text": "はい"},
        ]
        kept = [c["text"] for c in filter_vocalisation_cues(cues)]
        self.assertEqual(kept, ["え？", "あはは", "いいですか？", "うん", "イッちゃう", "はい"])


class JavModePipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.audio = Path(self.temp.name) / "test.wav"
        self.audio.touch()

    def test_crisp_asr_jav_mode_flags_and_keeps_raw_speaker_labels(self):
        asr = CrispASR(
            str(self.audio),
            language="en",
            backend="moss-diarize",
            model="auto",
            alignment_mode="force",
            word_timestamps=True,
            no_speaker_labels=True,
            frequency_penalty=0.0,
            jav_mode=True,
            jav_filter_vocalisations=True,
        )
        cmd = asr._build_command(self.audio, self.audio.with_suffix(""))
        self.assertEqual(cmd[cmd.index("-l") + 1], "ja")
        self.assertIn("--no-auto-aligner", cmd)
        self.assertNotIn("--require-word-timestamps", cmd)
        self.assertNotIn("--no-speaker-labels", cmd)
        self.assertEqual(cmd[cmd.index("--frequency-penalty") + 1], "0.2")

    def test_transcribe_jav_mode_runs_planner_and_skips_optimize_timing(self):
        import importlib

        transcribe_mod = importlib.import_module("app.core.bk_asr.transcribe")

        raw = ASRData([ASRDataSeg("(Speaker 1) ああ。はい！", 0, 2000)])
        fake_asr = MagicMock()
        fake_asr.run.return_value = raw
        cfg_obj = TranscribeConfig(
            transcribe_model=TranscribeModelEnum.CRISP_ASR,
            transcribe_language="en",
            crisp_asr_backend="moss-diarize",
            crisp_asr_model="moss-diarize::auto",
            crisp_asr_jav_mode=True,
            crisp_asr_jav_filter_vocalisations=True,
        )
        with patch.object(transcribe_mod, "CrispASR", return_value=fake_asr) as cls_mock, \
             patch.object(raw, "optimize_timing") as opt_mock:
            out = transcribe_mod.transcribe(str(self.audio), cfg_obj)
        self.assertTrue(cls_mock.call_args.kwargs["jav_mode"])
        opt_mock.assert_not_called()
        self.assertEqual([s.text for s in out.segments], ["ああ。", "はい！"])

    def test_build_jav_translation_prompt_modes(self):
        self.assertEqual(build_jav_translation_prompt("off", "my note"), "my note")
        p_nat = build_jav_translation_prompt("natural", "术语A=B")
        self.assertIn("忠实", p_nat)
        self.assertIn("术语A=B", p_nat)
        p_ero = build_jav_translation_prompt("erotic", "")
        self.assertIn("色气", p_ero)

    def test_task_factory_jav_mode_locks_settings(self):
        old_vals = {}
        names = (
            "transcribe_model",
            "transcribe_language",
            "need_split",
            "crisp_asr_jav_mode",
            "crisp_asr_jav_filter_vocalisations",
            "crisp_asr_jav_translation_style",
        )
        for n in names:
            old_vals[n] = getattr(cfg, n).value
        try:
            with patch.object(cfg, "save"):
                cfg.transcribe_model.value = TranscribeModelEnum.CRISP_ASR
                cfg.transcribe_language.value = TranscribeLanguageEnum.ENGLISH
                cfg.need_split.value = True
                cfg.crisp_asr_jav_mode.value = True
                cfg.crisp_asr_jav_filter_vocalisations.value = True
                cfg.crisp_asr_jav_translation_style.value = "erotic"

                t_task = TaskFactory.create_transcribe_task("sample.mp4", need_next_task=True)
                self.assertEqual(t_task.transcribe_config.transcribe_language, "ja")
                self.assertFalse(t_task.transcribe_config.need_word_time_stamp)
                self.assertTrue(t_task.transcribe_config.crisp_asr_jav_mode)

                s_task = TaskFactory.create_subtitle_task("sample.srt", need_next_task=False)
                self.assertTrue(s_task.subtitle_config.jav_mode)
                self.assertFalse(s_task.subtitle_config.need_split)
                self.assertEqual(s_task.subtitle_config.source_language, "日本語")
                self.assertEqual(s_task.subtitle_config.jav_translation_style, "erotic")
        finally:
            for n, v in old_vals.items():
                getattr(cfg, n).value = v


class JavModeWidgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_apply_jav_preset_updates_config_and_disables_aligner(self):
        from app.components.CrispASRSettingWidget import CrispASRSettingWidget

        names = (
            "crisp_asr_jav_mode",
            "crisp_asr_jav_filter_vocalisations",
            "crisp_asr_backend",
            "crisp_asr_model",
            "transcribe_language",
            "crisp_asr_use_vad",
            "crisp_asr_vad_method",
            "crisp_asr_separation_backend",
            "crisp_asr_alignment_mode",
            "crisp_asr_word_timestamps",
            "crisp_asr_frequency_penalty",
        )
        old_vals = {n: getattr(cfg, n).value for n in names}
        try:
            with patch.object(cfg, "save"):
                widget = CrispASRSettingWidget()
                try:
                    widget._apply_jav_preset()
                    self.assertTrue(cfg.crisp_asr_jav_mode.value)
                    self.assertTrue(cfg.crisp_asr_jav_filter_vocalisations.value)
                    self.assertEqual(cfg.crisp_asr_backend.value, "moss-diarize")
                    self.assertEqual(
                        cfg.crisp_asr_model.value,
                        "moss-ja-nsfw::MOSS-Transcribe-Diarize-JA-NSFW-BF16.gguf",
                    )
                    self.assertIs(cfg.transcribe_language.value, TranscribeLanguageEnum.JAPANESE)
                    self.assertEqual(cfg.crisp_asr_vad_method.value, "firered")
                    self.assertEqual(cfg.crisp_asr_alignment_mode.value, "native")
                    self.assertFalse(cfg.crisp_asr_word_timestamps.value)
                    self.assertEqual(cfg.crisp_asr_frequency_penalty.value, "0.2")
                    self.assertFalse(widget.alignment_card.isEnabled())
                    self.assertFalse(widget.aligner_card.isEnabled())
                    self.assertFalse(widget.word_card.isEnabled())
                    self.assertTrue(widget.jav_filter_vocalisations_card.isEnabled())
                    self.assertTrue(widget.jav_style_card.isEnabled())
                finally:
                    widget.deleteLater()
        finally:
            for n, v in old_vals.items():
                getattr(cfg, n).value = v


class MossJaNsfwIntegrationTests(unittest.TestCase):
    def test_discovers_existing_jav_sub_assets(self):
        from app.core.bk_asr.moss_ja_nsfw.runtime_assets import (
            find_existing_llama_runtime,
            find_existing_moss_pair,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rt = root / "runtime" / "llama-cpp"
            rt.mkdir(parents=True)
            for dll in ("ggml.dll", "ggml-base.dll", "llama.dll", "ggml-cuda.dll", "cublas64_13.dll"):
                (rt / dll).write_bytes(b"ok")
            managed = root / "asr-managed" / "ae1ef7bc9cbb"
            managed.mkdir(parents=True)
            m = managed / "MOSS-Transcribe-Diarize-JA-NSFW-BF16.gguf"
            p = managed / "mmproj-MOSS-Transcribe-Diarize-JA-NSFW-BF16.gguf"
            m.write_bytes(b"m")
            p.write_bytes(b"p")
            with patch.dict(os.environ, {"JAV_SUB_ROOT": ""}, clear=False):
                self.assertEqual(find_existing_llama_runtime(root, "cuda"), rt)
                self.assertEqual(find_existing_moss_pair(root), (m, p))

    def test_transcribe_routes_moss_ja_nsfw_and_runs_jav_planner(self):
        import importlib

        transcribe_mod = importlib.import_module("app.core.bk_asr.transcribe")
        moss_pkg = importlib.import_module("app.core.bk_asr.moss_ja_nsfw")
        raw = ASRData([ASRDataSeg("(Speaker 1) こんにちは。はい！", 0, 2000)])
        fake_asr = MagicMock()
        fake_asr.run.return_value = raw
        cfg_obj = TranscribeConfig(
            transcribe_model=TranscribeModelEnum.CRISP_ASR,
            transcribe_language="ja",
            crisp_asr_backend="moss-diarize",
            crisp_asr_model="moss-ja-nsfw::MOSS-Transcribe-Diarize-JA-NSFW-BF16.gguf",
            crisp_asr_jav_mode=True,
            crisp_asr_jav_filter_vocalisations=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "test.wav"
            wav.touch()
            with patch.object(moss_pkg, "MossJaNsfwASR", return_value=fake_asr) as cls_mock:
                out = transcribe_mod.transcribe(str(wav), cfg_obj)
        cls_mock.assert_called_once()
        self.assertEqual([s.text for s in out.segments], ["こんにちは。", "はい！"])

    def test_moss_transcribe_span_normalizes_speaker_and_splits_on_loop(self):
        from app.core.bk_asr.moss_ja_nsfw.asr import MossJaNsfwASR
        from app.core.bk_asr.moss_ja_nsfw.moss_ggml_engine import MossDecodeOutput
        import wave

        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "tone.wav"
            with wave.open(str(wav), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"\x00\x00" * (16000 * 30))
            asr = MossJaNsfwASR(str(wav), jav_mode=True)
            fake_engine = MagicMock()
            fake_engine.transcribe.side_effect = [
                MossDecodeOutput("loop loop", [], 1, 100, False, 0.1, 0.1, 0.1, loop_detected=True),
                MossDecodeOutput("[0.0][S01] はい [1.5]", [], 1, 10, False, 0.1, 0.1, 0.1),
                MossDecodeOutput("[0.0][S02] いいよ [2.0]", [], 1, 10, False, 0.1, 0.1, 0.1),
            ]
            segs = asr._transcribe_span(fake_engine, wav, 0.0, 30.0, "prompt")
        self.assertEqual([s.text for s in segs], ["(Speaker 1) はい", "(Speaker 2) いいよ"])
        self.assertEqual(fake_engine.transcribe.call_count, 3)

    def test_resolve_worker_python_prefers_sibling_python_for_pythonw(self):
        from app.core.bk_asr.moss_ja_nsfw.worker import resolve_worker_python

        with tempfile.TemporaryDirectory() as tmp:
            py_dir = Path(tmp)
            pyw = py_dir / "pythonw.exe"
            py = py_dir / "python.exe"
            pyw.write_bytes(b"")
            with patch("app.core.bk_asr.moss_ja_nsfw.worker.os.name", "nt"):
                self.assertEqual(resolve_worker_python(str(pyw)), str(pyw))
                py.write_bytes(b"")
                self.assertEqual(resolve_worker_python(str(pyw)), str(py))
                self.assertEqual(resolve_worker_python(str(py)), str(py))

    def test_moss_transcribe_span_uses_subprocess_engine_when_given_one(self):
        from app.core.bk_asr.moss_ja_nsfw.asr import MossJaNsfwASR
        from app.core.bk_asr.moss_ja_nsfw.worker import SpanDecodeResult, SubprocessMossEngine
        import wave

        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "tone.wav"
            with wave.open(str(wav), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"\x00\x00" * (16000 * 30))
            asr = MossJaNsfwASR(str(wav), jav_mode=True)
            fake_sub_engine = MagicMock(spec=SubprocessMossEngine)
            fake_sub_engine.transcribe_span.side_effect = [
                SpanDecodeResult("loop loop", loop_detected=True, generated_tokens=100),
                SpanDecodeResult("[0.0][S01] おはよう [1.5]", generated_tokens=10),
                SpanDecodeResult("[0.0][S02] こんにちは [2.0]", generated_tokens=10),
            ]
            segs = asr._transcribe_span(fake_sub_engine, wav, 0.0, 30.0, "prompt")
        self.assertEqual([s.text for s in segs], ["(Speaker 1) おはよう", "(Speaker 2) こんにちは"])
        self.assertEqual(fake_sub_engine.transcribe_span.call_count, 3)


if __name__ == "__main__":
    unittest.main()
