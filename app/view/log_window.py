"""Fast tailing log viewer with binary seek, rotation handling, and live filtering."""

import collections
import os
from pathlib import Path

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget
from qfluentwidgets import (
    CheckBox,
    FluentStyleSheet,
    PushButton,
    SearchLineEdit,
    TextEdit,
    isDarkTheme,
)

from app.config import LOG_PATH, RESOURCE_PATH

_ERROR_MARKERS = (" - ERROR - ", " - WARNING - ", " - CRITICAL - ", "Traceback (most recent call last):")


class LogWindow(QWidget):
    def __init__(self, parent=None, log_path: Path | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("日志查看器"))
        self.resize(900, 620)

        FluentStyleSheet.FLUENT_WINDOW.apply(self)

        theme = "dark" if isDarkTheme() else "light"
        qss_path = RESOURCE_PATH / "assets" / "qss" / theme / "demo.qss"
        if qss_path.is_file():
            with open(qss_path, encoding="utf-8") as f:
                self.setStyleSheet(f.read())

        self.setWindowModality(Qt.NonModal)
        self.setWindowFlags(
            Qt.Window
            | Qt.WindowCloseButtonHint
            | Qt.WindowMinMaxButtonsHint
        )

        layout = QVBoxLayout(self)

        # 顶部工具栏：打开目录 + 只看警告/错误 + 关键词筛选 + 清空
        top_layout = QHBoxLayout()
        top_layout.setSpacing(10)

        self.open_folder_btn = PushButton(self.tr("打开日志文件夹"), self)
        self.open_folder_btn.clicked.connect(self.open_log_folder)
        top_layout.addWidget(self.open_folder_btn)

        self.error_only_check = CheckBox(self.tr("仅显示警告/错误"), self)
        self.error_only_check.stateChanged.connect(self._render_filtered_lines)
        top_layout.addWidget(self.error_only_check)

        self.filter_input = SearchLineEdit(self)
        self.filter_input.setPlaceholderText(self.tr("按关键词筛选日志..."))
        self.filter_input.setMinimumWidth(220)
        self.filter_input.textChanged.connect(self._render_filtered_lines)
        self.filter_input.searchSignal.connect(self._render_filtered_lines)
        self.filter_input.clearSignal.connect(self._render_filtered_lines)
        top_layout.addWidget(self.filter_input, 1)

        self.clear_view_btn = PushButton(self.tr("清空显示"), self)
        self.clear_view_btn.clicked.connect(self.clear_view)
        top_layout.addWidget(self.clear_view_btn)

        layout.addLayout(top_layout)

        self.log_text = TextEdit(self)
        self.log_text.setReadOnly(True)
        layout.addWidget(self.log_text)

        self._lines: collections.deque[str] = collections.deque(maxlen=2000)
        self.log_path = Path(log_path) if log_path is not None else (LOG_PATH / "app.log")
        self.last_position = 0
        self.auto_scroll = True

        self.log_text.verticalScrollBar().valueChanged.connect(self.on_scroll_changed)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_log)

        self.load_last_lines(65536)
        self.timer.start(500)

    @staticmethod
    def _line_is_warning_or_error(line: str) -> bool:
        return any(marker in line for marker in _ERROR_MARKERS)

    def _matches_filter(self, line: str) -> bool:
        if self.error_only_check.isChecked() and not self._line_is_warning_or_error(line):
            return False
        keyword = self.filter_input.text().strip().lower()
        if keyword and keyword not in line.lower():
            return False
        return True

    def _render_filtered_lines(self):
        filtered = [line for line in self._lines if self._matches_filter(line)]
        self.log_text.setPlainText("".join(filtered))
        if self.auto_scroll:
            sb = self.log_text.verticalScrollBar()
            sb.setValue(sb.maximum())

    def clear_view(self):
        self._lines.clear()
        self.log_text.clear()

    def load_last_lines(self, read_size: int = 65536):
        """使用二进制 seek 仅读取日志文件末尾字节，避免大文件卡死 UI。"""
        if not self.log_path.is_file():
            self.last_position = 0
            self._lines.clear()
            self.log_text.setPlainText(self.tr("日志文件不存在"))
            return
        try:
            with open(self.log_path, "rb") as fh:
                fh.seek(0, os.SEEK_END)
                file_size = fh.tell()
                start_pos = max(0, file_size - max(1, int(read_size)))
                fh.seek(start_pos, os.SEEK_SET)
                raw = fh.read()
                self.last_position = fh.tell()

            content = raw.decode("utf-8", errors="ignore")
            if start_pos > 0:
                nl = content.find("\n")
                if nl != -1:
                    content = content[nl + 1 :]

            self._lines.clear()
            for line in content.splitlines(keepends=True):
                self._lines.append(line)
            if self._lines:
                self._lines.append(f"\n{'=' * 25}{self.tr('以上是历史日志')}{'=' * 25}\n\n")
            self._render_filtered_lines()
        except Exception as e:
            self.log_text.setPlainText(f"{self.tr('读取日志文件失败')}: {e}")

    def on_scroll_changed(self, value):
        scrollbar = self.log_text.verticalScrollBar()
        max_value = scrollbar.maximum()
        self.auto_scroll = max_value == 0 or (value >= max_value * 0.85)

    def update_log(self):
        """增量读取新写入的日志，并兼容日志文件轮转/截断。"""
        if not self.log_path.is_file():
            return
        try:
            file_size = self.log_path.stat().st_size
            if file_size < self.last_position:
                # 日志被轮转或截断，从新文件开头重新读取
                self.last_position = 0
            if file_size == self.last_position:
                return

            with open(self.log_path, "rb") as fh:
                fh.seek(self.last_position, os.SEEK_SET)
                raw = fh.read()
                self.last_position = fh.tell()

            new_content = raw.decode("utf-8", errors="ignore")
            if not new_content:
                return

            new_lines = new_content.splitlines(keepends=True)
            for line in new_lines:
                self._lines.append(line)
            self._render_filtered_lines()
        except Exception as e:
            self.log_text.setPlainText(f"{self.tr('读取日志文件出错')}: {e}")

    def showEvent(self, event):
        super().showEvent(event)
        if not self.timer.isActive():
            self.timer.start(500)

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)

    def closeEvent(self, event):
        self.timer.stop()
        super().closeEvent(event)

    def open_log_folder(self):
        """打开日志文件所在文件夹"""
        if os.name == "nt":
            os.startfile(str(LOG_PATH))
