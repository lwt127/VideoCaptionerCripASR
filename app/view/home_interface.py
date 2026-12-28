import os
import subprocess
import sys
from pathlib import Path

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import QSizePolicy, QStackedWidget, QVBoxLayout, QWidget
from qfluentwidgets import SegmentedWidget

from app.common.config import cfg
from app.components.pipeline_status_bar import PipelineStatusBar
from app.core.task_factory import TaskFactory
from app.view.subtitle_interface import SubtitleInterface
from app.view.task_creation_interface import TaskCreationInterface
from app.view.transcription_interface import TranscriptionInterface
from app.view.video_synthesis_interface import VideoSynthesisInterface


class HomeInterface(QWidget):

    def __init__(self, parent=None):
        super().__init__(parent)

        # 设置对象名称和样式
        self.setObjectName("HomeInterface")
        self.setStyleSheet(
            """
            HomeInterface{background: white}
        """
        )

        # 创建分段控件和堆叠控件
        self.pivot = SegmentedWidget(self)
        self.pivot.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)

        self.pipeline_bar = PipelineStatusBar(self)
        self.pipeline_bar.hide()

        self.stackedWidget = QStackedWidget(self)
        self.vBoxLayout = QVBoxLayout(self)

        # 添加子界面
        self.task_creation_interface = TaskCreationInterface(self)
        self.transcription_interface = TranscriptionInterface(self)
        self.subtitle_optimization_interface = SubtitleInterface(self)
        self.video_synthesis_interface = VideoSynthesisInterface(self)

        self.addSubInterface(
            self.task_creation_interface, "TaskCreationInterface", self.tr("任务创建")
        )
        self.addSubInterface(
            self.transcription_interface, "TranscriptionInterface", self.tr("语音转录")
        )
        self.addSubInterface(
            self.subtitle_optimization_interface,
            "SubtitleInterface",
            self.tr("字幕优化与翻译"),
        )
        self.addSubInterface(
            self.video_synthesis_interface,
            "VideoSynthesisInterface",
            self.tr("字幕视频合成"),
        )

        self.vBoxLayout.addWidget(self.pivot)
        self.vBoxLayout.addWidget(self.pipeline_bar)
        self.vBoxLayout.addWidget(self.stackedWidget)
        self.vBoxLayout.setContentsMargins(30, 10, 30, 30)

        self.stackedWidget.currentChanged.connect(self.onCurrentIndexChanged)
        self.stackedWidget.setCurrentWidget(self.task_creation_interface)
        self.pivot.setCurrentItem("TaskCreationInterface")

        self.task_creation_interface.finished.connect(self.switch_to_transcription)
        self.task_creation_interface.open_transcription_requested.connect(
            lambda: self.stackedWidget.setCurrentWidget(self.transcription_interface)
        )
        self.transcription_interface.finished.connect(
            self.switch_to_subtitle_optimization
        )
        self.transcription_interface.progress_updated.connect(
            self._on_transcription_progress
        )
        self.transcription_interface.error_occurred.connect(
            lambda err: self._on_pipeline_error(1, err)
        )
        self.subtitle_optimization_interface.finished.connect(
            self.switch_to_video_synthesis
        )
        self.subtitle_optimization_interface.progress_updated.connect(
            lambda val, msg: self.pipeline_bar.update_stage_progress(2, val, msg)
        )
        self.subtitle_optimization_interface.error_occurred.connect(
            lambda err: self._on_pipeline_error(2, err)
        )
        self.video_synthesis_interface.progress_updated.connect(
            lambda val, msg: self.pipeline_bar.update_stage_progress(3, val, msg)
        )
        self.video_synthesis_interface.finished.connect(
            lambda: self.pipeline_bar.complete_stage(3)
        )
        self.video_synthesis_interface.error_occurred.connect(
            lambda err: self._on_pipeline_error(3, err)
        )
        self.pipeline_bar.retry_requested.connect(self._on_retry_stage)
        self.pipeline_bar.open_srt_requested.connect(self._open_srt_file)

    def _on_transcription_progress(self, value: int, message: str):
        if value < 20:
            stage_pct = int((value / 20.0) * 100)
            self.pipeline_bar.update_stage_progress(0, stage_pct, message)
        else:
            self.pipeline_bar.complete_stage(0)
            stage_pct = int(((value - 20) / 80.0) * 100)
            self.pipeline_bar.update_stage_progress(1, stage_pct, message)

    def _on_pipeline_error(self, stage_idx: int, error_msg: str):
        self.pipeline_bar.show()
        self.pipeline_bar.mark_failed(stage_idx, error_msg)

    def _on_retry_stage(self, stage_idx: int):
        if stage_idx in (0, 1):
            self.pipeline_bar.start_stage(0, self.tr("正在重新抽取音频..."))
            self.stackedWidget.setCurrentWidget(self.transcription_interface)
            self.pivot.setCurrentItem("TranscriptionInterface")
            self.transcription_interface.process()
        elif stage_idx == 2:
            self.pipeline_bar.start_stage(2, self.tr("正在重试字幕优化/翻译..."))
            self.stackedWidget.setCurrentWidget(self.subtitle_optimization_interface)
            self.pivot.setCurrentItem("SubtitleInterface")
            self.subtitle_optimization_interface.process()
        elif stage_idx == 3:
            self.pipeline_bar.start_stage(3, self.tr("正在重试视频合成..."))
            self.stackedWidget.setCurrentWidget(self.video_synthesis_interface)
            self.pivot.setCurrentItem("VideoSynthesisInterface")
            self.video_synthesis_interface.process()

    def _open_srt_file(self, srt_path: str):
        path = Path(srt_path)
        if not str(path):
            return
        if sys.platform == "win32":
            if path.exists():
                subprocess.Popen(["explorer", f"/select,{path}"])
            elif path.parent.exists():
                os.startfile(str(path.parent))
        elif sys.platform == "darwin":
            target = str(path if path.exists() else path.parent)
            subprocess.Popen(["open", target])
        else:
            target = str(path.parent if path.parent.exists() else path)
            subprocess.Popen(["xdg-open", target])

    def switch_to_transcription(self, file_path):
        # 切换到转录界面
        self.pipeline_bar.reset_pipeline(need_video=bool(cfg.need_video.value))
        self.pipeline_bar.show()
        self.pipeline_bar.start_stage(0, self.tr("正在抽取音频..."))
        transcribe_task = TaskFactory.create_transcribe_task(
            file_path, need_next_task=True
        )
        self.transcription_interface.set_task(transcribe_task)
        self.transcription_interface.process()
        self.stackedWidget.setCurrentWidget(self.transcription_interface)
        self.pivot.setCurrentItem("TranscriptionInterface")

    def switch_to_subtitle_optimization(self, file_path, video_path):
        # 切换到字幕处理界面
        self.pipeline_bar.complete_stage(0)
        self.pipeline_bar.complete_stage(1)
        self.pipeline_bar.set_srt_path(file_path)
        self.pipeline_bar.show()
        self.pipeline_bar.start_stage(2, self.tr("正在优化/翻译字幕..."))
        subtitle_task = TaskFactory.create_subtitle_task(
            file_path, video_path, need_next_task=True
        )
        self.subtitle_optimization_interface.set_task(subtitle_task)
        self.subtitle_optimization_interface.process()
        self.stackedWidget.setCurrentWidget(self.subtitle_optimization_interface)
        self.pivot.setCurrentItem("SubtitleInterface")

    def switch_to_video_synthesis(self, video_path, subtitle_path):
        # 切换到视频合成界面
        self.pipeline_bar.complete_stage(2)
        self.pipeline_bar.set_srt_path(subtitle_path)
        self.pipeline_bar.show()
        if not bool(cfg.need_video.value):
            self.pipeline_bar.skip_stage(3)
        else:
            self.pipeline_bar.start_stage(3, self.tr("正在合成视频..."))
        synthesis_task = TaskFactory.create_synthesis_task(
            video_path, subtitle_path, need_next_task=True
        )
        self.video_synthesis_interface.set_task(synthesis_task)
        self.video_synthesis_interface.process()
        self.stackedWidget.setCurrentWidget(self.video_synthesis_interface)
        self.pivot.setCurrentItem("VideoSynthesisInterface")

    def addSubInterface(self, widget, objectName, text):
        # 添加子界面到堆叠控件和分段控件
        widget.setObjectName(objectName)
        self.stackedWidget.addWidget(widget)
        self.pivot.addItem(
            routeKey=objectName,
            text=text,
            onClick=lambda: self.stackedWidget.setCurrentWidget(widget),
        )

    def onCurrentIndexChanged(self, index):
        # 当堆叠控件的当前索引改变时，更新分段控件的当前项
        widget = self.stackedWidget.widget(index)
        if widget:
            self.pivot.setCurrentItem(widget.objectName())

    def closeEvent(self, event):
        # 关闭事件，关闭所有子界面
        self.task_creation_interface.close()
        self.transcription_interface.close()
        self.subtitle_optimization_interface.close()
        self.video_synthesis_interface.close()
        super().closeEvent(event)
