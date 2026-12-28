"""4-stage pipeline stepper with elapsed/ETA timing, failed-stage retry, and SRT quick open."""

from __future__ import annotations

import os
import time
from typing import Optional

from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget
from qfluentwidgets import (
    CaptionLabel,
    CardWidget,
    FluentIcon as FIF,
    PrimaryPushButton,
    PushButton,
)

_STAGE_GLYPHS = {
    "pending": "○",
    "running": "●",
    "done": "✓",
    "failed": "✕",
    "skipped": "—",
}

_STAGE_COLORS = {
    "pending": "#888888",
    "running": "#10B981",
    "done": "#13A10E",
    "failed": "#E81123",
    "skipped": "#6B7280",
}


class PipelineStatusBar(CardWidget):
    """Compact 4-stage pipeline progress header shown inside HomeInterface."""

    retry_requested = pyqtSignal(int)
    open_srt_requested = pyqtSignal(str)

    STAGE_COUNT = 4

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._stage_names = [
            self.tr("1. 抽取音频"),
            self.tr("2. 语音转录"),
            self.tr("3. 字幕优化/翻译"),
            self.tr("4. 视频合成"),
        ]
        self._states = ["pending"] * self.STAGE_COUNT
        self._active_stage: Optional[int] = None
        self._failed_stage: Optional[int] = None
        self._stage_started_at: Optional[float] = None
        self._stage_progress: int = 0
        self._stage_message: str = ""
        self._srt_path: str = ""

        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(1000)
        self._elapsed_timer.timeout.connect(self._refresh_detail_text)

        self._init_ui()
        self._refresh_stage_labels()

    @property
    def failed_stage(self) -> Optional[int]:
        return self._failed_stage

    @property
    def srt_path(self) -> str:
        return self._srt_path

    @staticmethod
    def format_duration(seconds: float) -> str:
        secs = max(0, int(round(seconds)))
        h, rem = divmod(secs, 3600)
        m, s = divmod(rem, 60)
        if h > 0:
            return f"{h:d}:{m:02d}:{s:02d}"
        return f"{m:02d}:{s:02d}"

    def _init_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 10, 16, 10)
        root.setSpacing(6)

        # Row 1: 4 stage indicators
        stages_row = QHBoxLayout()
        stages_row.setSpacing(8)
        self.stage_labels: list[CaptionLabel] = []
        self.arrow_labels: list[CaptionLabel] = []

        for idx in range(self.STAGE_COUNT):
            lbl = CaptionLabel(self)
            lbl.setAlignment(Qt.AlignCenter)
            self.stage_labels.append(lbl)
            stages_row.addWidget(lbl)
            if idx < self.STAGE_COUNT - 1:
                arrow = CaptionLabel("›", self)
                arrow.setStyleSheet("color: #666666; font-size: 13px;")
                arrow.setAlignment(Qt.AlignCenter)
                self.arrow_labels.append(arrow)
                stages_row.addWidget(arrow)
        stages_row.addStretch(1)
        root.addLayout(stages_row)

        # Row 2: detail text + Elapsed/ETA + action buttons
        detail_row = QHBoxLayout()
        detail_row.setSpacing(10)
        self.detail_label = CaptionLabel(self.tr("准备就绪"), self)
        self.detail_label.setStyleSheet("color: #9CA3AF; font-size: 12px;")
        self.detail_label.setWordWrap(True)
        detail_row.addWidget(self.detail_label, 1)

        self.open_srt_btn = PushButton(FIF.DOCUMENT, self.tr("打开已生成 SRT"), self)
        self.open_srt_btn.setFixedHeight(28)
        self.open_srt_btn.clicked.connect(self._on_open_srt_clicked)
        self.open_srt_btn.hide()
        detail_row.addWidget(self.open_srt_btn)

        self.retry_btn = PrimaryPushButton(FIF.SYNC, self.tr("从失败步骤重试"), self)
        self.retry_btn.setFixedHeight(28)
        self.retry_btn.clicked.connect(self._on_retry_clicked)
        self.retry_btn.hide()
        detail_row.addWidget(self.retry_btn)

        root.addLayout(detail_row)

    def _on_open_srt_clicked(self):
        if self._srt_path:
            self.open_srt_requested.emit(self._srt_path)

    def _on_retry_clicked(self):
        if self._failed_stage is not None:
            self.retry_requested.emit(self._failed_stage)

    def _refresh_stage_labels(self):
        for idx, lbl in enumerate(self.stage_labels):
            state = self._states[idx]
            glyph = _STAGE_GLYPHS.get(state, "○")
            color = _STAGE_COLORS.get(state, "#888888")
            weight = "bold" if state in ("running", "failed") else "normal"
            lbl.setText(f"{glyph} {self._stage_names[idx]}")
            lbl.setStyleSheet(
                f"color: {color}; font-weight: {weight}; font-size: 12px; padding: 0 2px;"
            )

    def _refresh_detail_text(self):
        if self._failed_stage is not None:
            return
        if self._active_stage is None:
            return
        parts = []
        if self._stage_message:
            parts.append(self._stage_message)
        if self._stage_started_at is not None:
            elapsed = max(0.0, time.monotonic() - self._stage_started_at)
            timing = self.tr("已用 {0}").format(self.format_duration(elapsed))
            if elapsed >= 3.0 and 2 <= self._stage_progress < 100:
                eta = elapsed * (100.0 - self._stage_progress) / float(self._stage_progress)
                timing += " · " + self.tr("预计剩余 {0}").format(self.format_duration(eta))
            parts.append(timing)
        self.detail_label.setText("  |  ".join(parts) if parts else self._stage_names[self._active_stage])
        self.detail_label.setStyleSheet("color: #9CA3AF; font-size: 12px;")

    def reset_pipeline(self, need_video: bool = True):
        self._elapsed_timer.stop()
        self._states = ["pending"] * self.STAGE_COUNT
        if not need_video:
            self._states[3] = "skipped"
        self._active_stage = None
        self._failed_stage = None
        self._stage_started_at = None
        self._stage_progress = 0
        self._stage_message = ""
        self._srt_path = ""
        self.retry_btn.hide()
        self.open_srt_btn.hide()
        self.detail_label.setText(self.tr("准备就绪"))
        self.detail_label.setStyleSheet("color: #9CA3AF; font-size: 12px;")
        self._refresh_stage_labels()

    def start_stage(self, stage_idx: int, message: str = ""):
        if not (0 <= stage_idx < self.STAGE_COUNT):
            return
        self._failed_stage = None
        self.retry_btn.hide()
        self._states[stage_idx] = "running"
        self._active_stage = stage_idx
        self._stage_started_at = time.monotonic()
        self._stage_progress = 0
        self._stage_message = message or self._stage_names[stage_idx]
        self._refresh_stage_labels()
        self._refresh_detail_text()
        if not self._elapsed_timer.isActive():
            self._elapsed_timer.start()

    def update_stage_progress(self, stage_idx: int, progress: int, message: str = ""):
        if not (0 <= stage_idx < self.STAGE_COUNT):
            return
        if self._states[stage_idx] != "running":
            self.start_stage(stage_idx, message)
        self._active_stage = stage_idx
        self._stage_progress = max(0, min(100, int(progress)))
        if message:
            self._stage_message = message
        self._refresh_detail_text()

    def complete_stage(self, stage_idx: int):
        if not (0 <= stage_idx < self.STAGE_COUNT):
            return
        self._states[stage_idx] = "done"
        if self._active_stage == stage_idx:
            self._active_stage = None
            self._stage_started_at = None
            self._elapsed_timer.stop()
            self.detail_label.setText(
                self.tr("{0} 已完成").format(self._stage_names[stage_idx])
            )
            self.detail_label.setStyleSheet("color: #13A10E; font-size: 12px;")
        self._refresh_stage_labels()

    def skip_stage(self, stage_idx: int):
        if not (0 <= stage_idx < self.STAGE_COUNT):
            return
        self._states[stage_idx] = "skipped"
        if self._active_stage == stage_idx:
            self._active_stage = None
            self._stage_started_at = None
            self._elapsed_timer.stop()
        self._refresh_stage_labels()

    def mark_failed(self, stage_idx: int, error_msg: str):
        if not (0 <= stage_idx < self.STAGE_COUNT):
            return
        self._elapsed_timer.stop()
        self._states[stage_idx] = "failed"
        self._active_stage = None
        self._failed_stage = stage_idx
        summary = (error_msg or "").strip().splitlines()[0] if error_msg else self.tr("未知错误")
        if len(summary) > 120:
            summary = summary[:117] + "..."
        self.detail_label.setText(
            self.tr("{0} 失败：{1}").format(self._stage_names[stage_idx], summary)
        )
        self.detail_label.setToolTip(error_msg or "")
        self.detail_label.setStyleSheet("color: #E81123; font-size: 12px;")
        self.retry_btn.show()
        self._refresh_stage_labels()

    def set_srt_path(self, srt_path: str):
        path = (srt_path or "").strip()
        if path and os.path.exists(path):
            self._srt_path = path
            self.open_srt_btn.setToolTip(path)
            self.open_srt_btn.show()
        elif path:
            self._srt_path = path
            self.open_srt_btn.setToolTip(path)
            self.open_srt_btn.show()

    def hideEvent(self, event):
        self._elapsed_timer.stop()
        super().hideEvent(event)
