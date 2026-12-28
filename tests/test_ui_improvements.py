"""Offline unit tests for the 5 UI/UX improvements."""

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtWidgets import QApplication

from app.common.config import cfg
from app.components.CrispASRSettingWidget import CrispASRSettingWidget
from app.components.pipeline_status_bar import PipelineStatusBar
from app.core.entities import (
    BatchTaskStatus,
    BatchTaskType,
    TranscribeConfig,
    TranscribeLanguageEnum,
    TranscribeModelEnum,
)
from app.thread.batch_process_thread import BatchProcessThread, BatchTask
from app.thread.transcript_thread import TranscriptThread
from app.view.batch_process_interface import BatchProcessInterface
from app.view.log_window import LogWindow
from app.view.setting_interface import SettingInterface
from app.view.task_creation_interface import TaskCreationInterface


class CrispASRWidgetOrganizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_groups_and_moss_ja_nsfw_disables_unused_cards(self):
        names = (
            "crisp_asr_backend",
            "crisp_asr_model",
            "crisp_asr_use_vad",
            "crisp_asr_jav_mode",
            "transcribe_language",
        )
        old = {n: getattr(cfg, n).value for n in names}
        try:
            with patch.object(cfg, "save"):
                cfg.crisp_asr_backend.value = "moss-diarize"
                cfg.crisp_asr_model.value = "moss-ja-nsfw::MOSS-Transcribe-Diarize-JA-NSFW-BF16.gguf"
                cfg.crisp_asr_use_vad.value = True
                w = CrispASRSettingWidget()
                try:
                    self.assertFalse(w.advanced_expand_card.isExpand)
                    self.assertFalse(w.vad_card.isEnabled())
                    self.assertFalse(w.vad_method_card.isEnabled())
                    self.assertFalse(w.chunk_seconds_card.isEnabled())
                    self.assertFalse(w.freq_penalty_card.isEnabled())
                    self.assertFalse(w.hotwords_boost_card.isEnabled())
                    self.assertTrue(w.separation_card.isEnabled())
                    self.assertTrue(w.hotwords_card.isEnabled())
                    self.assertIn("RMS", w.vad_card.contentLabel.text())

                    # Switching to whisper re-enables VAD controls
                    w._refresh_language_and_lid("whisper", "whisper::ggml-base.bin", keep_saved=True)
                    self.assertTrue(w.vad_card.isEnabled())
                    self.assertTrue(w.vad_method_card.isEnabled())
                    self.assertTrue(w.chunk_seconds_card.isEnabled())
                    self.assertTrue(w.freq_penalty_card.isEnabled())
                    self.assertTrue(w.hotwords_boost_card.isEnabled())
                finally:
                    w.deleteLater()
        finally:
            for n, v in old.items():
                getattr(cfg, n).value = v


class PipelineStatusBarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_stage_progression_failure_retry_and_open_srt(self):
        bar = PipelineStatusBar()
        self.addCleanup(bar.deleteLater)
        retries = []
        opened = []
        bar.retry_requested.connect(retries.append)
        bar.open_srt_requested.connect(opened.append)

        bar.reset_pipeline(need_video=True)
        bar.start_stage(0, "抽取音频")
        bar.complete_stage(0)
        bar.start_stage(1, "转录")
        bar.update_stage_progress(1, 50, "MOSS [1/2]")
        bar.complete_stage(1)
        bar.set_srt_path(r"C:\tmp\jur-472.srt")
        self.assertFalse(bar.open_srt_btn.isHidden())

        bar.start_stage(2, "翻译")
        bar.mark_failed(2, "agy timeout\nstacktrace...")
        self.assertEqual(bar.failed_stage, 2)
        self.assertFalse(bar.retry_btn.isHidden())
        self.assertTrue(bar.stage_labels[1].text().startswith("✓"))
        self.assertTrue(bar.stage_labels[2].text().startswith("✕"))

        bar.retry_btn.click()
        bar.open_srt_btn.click()
        self.assertEqual(retries, [2])
        self.assertEqual(opened, [r"C:\tmp\jur-472.srt"])
        self.assertEqual(PipelineStatusBar.format_duration(75), "01:15")
        self.assertEqual(PipelineStatusBar.format_duration(3661), "1:01:01")


class HomeSummaryBarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_summary_chips_and_jav_quick_toggle(self):
        names = (
            "transcribe_model",
            "crisp_asr_jav_mode",
            "crisp_asr_model",
            "crisp_asr_use_gpu",
            "transcribe_language",
            "target_language",
            "need_translate",
        )
        old = {n: getattr(cfg, n).value for n in names}
        try:
            with patch.object(cfg, "save"):
                cfg.transcribe_model.value = TranscribeModelEnum.CRISP_ASR
                cfg.crisp_asr_jav_mode.value = True
                cfg.crisp_asr_model.value = "moss-ja-nsfw::MOSS-Transcribe-Diarize-JA-NSFW-BF16.gguf"
                cfg.crisp_asr_use_gpu.value = True
                cfg.transcribe_language.value = TranscribeLanguageEnum.JAPANESE
                cfg.need_translate.value = True
                w = TaskCreationInterface()
                try:
                    self.assertIn("MOSS-JA-NSFW", w.asr_chip.text())
                    self.assertIn("GPU", w.asr_chip.text())
                    self.assertFalse(hasattr(w, "donate_button"))
                    w.jav_chip.click()
                    self.assertFalse(cfg.crisp_asr_jav_mode.value)
                    w.jav_chip.click()
                    self.assertTrue(cfg.crisp_asr_jav_mode.value)
                finally:
                    w.deleteLater()
        finally:
            for n, v in old.items():
                getattr(cfg, n).value = v


class BatchGpuGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_gpu_asr_serialization_allows_subtitle_task_concurrently(self):
        bp = BatchProcessThread()
        bp.set_serialize_gpu_asr(True)

        fake_trans_task_1 = MagicMock()
        fake_trans_task_1.transcribe_config = TranscribeConfig(
            transcribe_model=TranscribeModelEnum.CRISP_ASR,
            crisp_asr_use_gpu=True,
        )
        t1 = BatchTask("a.mp4", BatchTaskType.FULL_PROCESS, fake_trans_task_1)
        t1.status = BatchTaskStatus.RUNNING
        t1.current_thread = MagicMock(spec=TranscriptThread)
        bp.current_tasks["a.mp4"] = t1

        fake_trans_task_2 = MagicMock()
        fake_trans_task_2.transcribe_config = TranscribeConfig(
            transcribe_model=TranscribeModelEnum.CRISP_ASR,
            crisp_asr_use_gpu=True,
        )
        t2 = BatchTask("b.mp4", BatchTaskType.FULL_PROCESS, fake_trans_task_2)
        t3 = BatchTask("c.srt", BatchTaskType.SUBTITLE)

        with patch.object(bp, "start"):
            bp.add_task(t2)
            bp.add_task(t3)

        # With t1 actively running GPU ASR, t2 must wait while t3 (subtitle-only) runs!
        picked = bp._pop_next_runnable_task()
        self.assertIs(picked, t3)
        self.assertIsNone(bp._pop_next_runnable_task())

        # Once t1 finishes, t2 becomes runnable
        t1.status = BatchTaskStatus.COMPLETED
        picked2 = bp._pop_next_runnable_task()
        self.assertIs(picked2, t2)

    def test_batch_ui_warning_retry_failed_and_actions_column(self):
        old_model = cfg.transcribe_model.value
        old_gpu = cfg.crisp_asr_use_gpu.value
        old_conc = cfg.batch_concurrent_tasks.value
        try:
            with patch.object(cfg, "save"):
                cfg.transcribe_model.value = TranscribeModelEnum.CRISP_ASR
                cfg.crisp_asr_use_gpu.value = True
                cfg.batch_concurrent_tasks.value = 3
                ui = BatchProcessInterface()
                try:
                    self.assertEqual(ui.task_table.columnCount(), 4)
                    self.assertTrue(ui.gpu_serialize_check.isChecked())
                    self.assertTrue(ui.gpu_warning_label.isHidden())

                    ui.gpu_serialize_check.setChecked(False)
                    self.assertFalse(ui.gpu_warning_label.isHidden())

                    ui.add_task_to_table("fail.mp4")
                    self.assertFalse(ui.retry_failed_btn.isEnabled())
                    ui.on_task_error("fail.mp4", "Boom detail")
                    self.assertTrue(ui.retry_failed_btn.isEnabled())
                    self.assertEqual(ui.task_table.item(0, 2).toolTip(), "Boom detail")

                    with patch.object(ui.batch_thread, "add_task") as mock_add:
                        ui.retry_failed_tasks()
                        mock_add.assert_called_once()
                    self.assertFalse(ui.retry_failed_btn.isEnabled())
                finally:
                    ui.deleteLater()
        finally:
            cfg.transcribe_model.value = old_model
            cfg.crisp_asr_use_gpu.value = old_gpu
            cfg.batch_concurrent_tasks.value = old_conc


class SettingTabsAndLogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_setting_interface_has_four_tabs(self):
        w = SettingInterface()
        try:
            self.assertEqual(set(w._tab_scrolls.keys()), {"transcribe", "llm_translate", "output", "general"})
            w.switch_to_tab("llm_translate")
            self.assertIs(w.stackedWidget.currentWidget(), w._tab_scrolls["llm_translate"])
            w.switch_to_tab("output")
            self.assertIs(w.stackedWidget.currentWidget(), w._tab_scrolls["output"])
        finally:
            w.deleteLater()

    def test_log_window_tail_read_and_error_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "app.log"
            lines = [f"INFO line {i}\n" for i in range(100)]
            lines.append("2026-12-28 07:00:00 - test - ERROR - boom failure\n")
            lines.append("2026-12-28 07:00:01 - test - WARNING - minor warning\n")
            log_file.write_text("".join(lines), encoding="utf-8")

            win = LogWindow(log_path=log_file)
            try:
                self.assertIn("INFO line 99", win.log_text.toPlainText())
                win.error_only_check.setChecked(True)
                filtered = win.log_text.toPlainText()
                self.assertIn("boom failure", filtered)
                self.assertIn("minor warning", filtered)
                self.assertNotIn("INFO line 99", filtered)

                win.filter_input.setText("boom")
                kw_filtered = win.log_text.toPlainText()
                self.assertIn("boom failure", kw_filtered)
                self.assertNotIn("minor warning", kw_filtered)
            finally:
                win.close()
                win.deleteLater()

    def test_logger_uses_rotating_file_handler(self):
        from app.core.utils import logger as logger_mod

        root = logging.getLogger()
        old_handlers = list(root.handlers)
        old_flag = logger_mod._handlers_configured
        try:
            for h in old_handlers:
                root.removeHandler(h)
            logger_mod._handlers_configured = False
            with tempfile.TemporaryDirectory() as tmp:
                lf = Path(tmp) / "rotate.log"
                logger_mod._configure_root_handlers(
                    logging.INFO, "%(message)s", "%(message)s", "%Y-%m-%d", str(lf), False
                )
                rotating = [h for h in root.handlers if isinstance(h, RotatingFileHandler)]
                self.assertEqual(len(rotating), 1)
                self.assertEqual(rotating[0].maxBytes, 10 * 1024 * 1024)
                self.assertEqual(rotating[0].backupCount, 3)
                for h in list(root.handlers):
                    root.removeHandler(h)
                    h.close()
        finally:
            for h in list(root.handlers):
                root.removeHandler(h)
            for h in old_handlers:
                root.addHandler(h)
            logger_mod._handlers_configured = old_flag


if __name__ == "__main__":
    unittest.main()
