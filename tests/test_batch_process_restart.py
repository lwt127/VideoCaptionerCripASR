"""Regression tests for batch task failure state and restart availability."""

import os
import unittest
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtWidgets import QApplication

from app.core.entities import BatchTaskStatus, BatchTaskType
from app.thread.batch_process_thread import BatchProcessThread, BatchTask
from app.view.batch_process_interface import BatchProcessInterface


class BatchProcessFailureRestartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_progress_wrappers_ignore_events_after_error(self):
        worker = BatchProcessThread()
        emitted_progress = []
        emitted_errors = []
        worker.task_progress.connect(
            lambda path, progress, msg: emitted_progress.append((path, progress, msg))
        )
        worker.task_error.connect(
            lambda path, err: emitted_errors.append((path, err))
        )

        for wrapper_name, task_type in (
            ("_on_progress_wrapper", BatchTaskType.SUBTITLE),
            ("_on_trans_sub_progress_wrapper", BatchTaskType.TRANS_SUB),
            ("_on_trans_sub_subtitle_progress_wrapper", BatchTaskType.TRANS_SUB),
        ):
            with self.subTest(wrapper=wrapper_name):
                emitted_progress.clear()
                emitted_errors.clear()
                fake_thread = MagicMock()
                task = BatchTask("sample.srt", task_type)
                task.status = BatchTaskStatus.RUNNING
                task.current_thread = fake_thread
                worker.threads.append(fake_thread)

                # Simulate SubtitleThread: error.emit(...) followed by progress.emit(100, "优化失败")
                worker._on_error_wrapper(task, "LLM error")
                getattr(worker, wrapper_name)(task, 100, "优化失败")

                self.assertEqual(task.status, BatchTaskStatus.FAILED)
                self.assertEqual(emitted_errors, [("sample.srt", "LLM error")])
                self.assertEqual(emitted_progress, [])
                self.assertNotIn(fake_thread, worker.threads)

    def test_ui_keeps_failed_status_and_allows_restart_after_late_progress(self):
        ui = BatchProcessInterface()
        self.addCleanup(ui.deleteLater)
        ui.task_type_combo.setCurrentIndex(
            list(BatchTaskType).index(BatchTaskType.SUBTITLE)
        )

        file_path = "sample.srt"
        ui.add_task_to_table(file_path)
        ui.update_task_progress(file_path, 5, "字幕断句...")
        self.assertTrue(ui._is_row_status(0, BatchTaskStatus.RUNNING))

        # Task fails, followed by a late progress signal ("优化失败" / "最佳化失敗")
        ui.on_task_error(file_path, "OpenAI API 测试失败")
        ui.update_task_progress(file_path, 100, "优化失败")

        self.assertTrue(ui._is_row_status(0, BatchTaskStatus.FAILED))
        ui.task_table.selectRow(0)
        self.assertEqual(ui.get_selected_restartable_file_paths(), [file_path])

        # Verify restarting resets row back to WAITING and allows new progress updates
        with patch.object(ui.batch_thread, "add_task") as mock_add_task:
            self.assertTrue(ui._submit_tasks([file_path], restart=True))
            mock_add_task.assert_called_once()

        self.assertTrue(ui._is_row_status(0, BatchTaskStatus.WAITING))
        ui.update_task_progress(file_path, 10, "优化字幕...")
        self.assertTrue(ui._is_row_status(0, BatchTaskStatus.RUNNING))


if __name__ == "__main__":
    unittest.main()
