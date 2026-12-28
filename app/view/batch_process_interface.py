from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QComboBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QProgressBar,
    QFileDialog,
    QSizePolicy,
    QAbstractItemView,
)
from PyQt5.QtGui import QDesktopServices, QColor, QFont
from PyQt5.QtCore import QUrl
from qfluentwidgets import (
    CaptionLabel,
    CheckBox,
    ComboBox,
    MessageBox,
    PushButton,
    TableWidget,
    TransparentToolButton,
    ProgressBar,
    InfoBar,
    InfoBarPosition,
    RoundMenu,
    Action,
    SpinBox,
    BodyLabel,
    FluentIcon as FIF,
)
import os

from app.common.config import cfg
from app.common.signal_bus import signalBus
from app.components.crisp_asr_license_dialog import ensure_crispasr_license
from app.core.task_factory import TaskFactory

from app.thread.batch_process_thread import (
    BatchProcessThread,
    BatchTask,
    BatchTaskStatus,
)
from app.core.entities import (
    SupportedAudioFormats,
    SupportedVideoFormats,
    SupportedSubtitleFormats,
    TranscribeModelEnum,
)
from app.core.entities import BatchTaskType, BatchTaskStatus


class BatchProcessInterface(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.setObjectName("batchProcessInterface")
        self.setWindowTitle(self.tr("批量处理"))
        self.setAcceptDrops(True)
        self.batch_thread = BatchProcessThread()

        self.init_ui()
        self.setup_connections()

    def init_ui(self):
        # 创建主布局
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(16, 16, 16, 16)
        main_layout.setSpacing(8)

        # 顶部控制区域
        top_layout = QHBoxLayout()
        top_layout.setSpacing(8)

        # 任务类型选择
        self.task_type_combo = ComboBox()
        for task_type in BatchTaskType:
            self.task_type_combo.addItem(self.tr(str(task_type)), userData=task_type)
        self.task_type_combo.setCurrentIndex(
            list(BatchTaskType).index(BatchTaskType.FULL_PROCESS)
        )

        # 控制按钮
        self.add_file_btn = PushButton(self.tr("添加文件"), icon=FIF.ADD)
        self.start_all_btn = PushButton(self.tr("开始处理"), icon=FIF.PLAY)
        self.retry_failed_btn = PushButton(self.tr("重试失败"), icon=FIF.SYNC)
        self.retry_failed_btn.setEnabled(False)
        self.clear_btn = PushButton(self.tr("清空列表"), icon=FIF.DELETE)

        # GPU 转录串行保护
        self.gpu_serialize_check = CheckBox(self.tr("GPU 转录串行"))
        self.gpu_serialize_check.setChecked(True)
        self.gpu_serialize_check.setToolTip(
            self.tr("开启后本地 GPU 转录一次只跑 1 个（避免爆显存），翻译/字幕步骤仍会并行")
        )

        # 并行任务数量
        self.concurrent_label = BodyLabel(self.tr("并行数"))
        self.concurrent_spin = SpinBox()
        self.concurrent_spin.setRange(1, 8)
        self.concurrent_spin.setValue(int(cfg.batch_concurrent_tasks.value))
        self.concurrent_spin.setToolTip(
            self.tr("同时处理的任务数。GPU 显存充足时可调高以提升吞吐。")
        )
        self.concurrent_spin.setMinimumWidth(110)

        # 添加到顶部布局
        top_layout.addWidget(self.task_type_combo)
        top_layout.addWidget(self.add_file_btn)
        top_layout.addWidget(self.retry_failed_btn)
        top_layout.addWidget(self.clear_btn)

        top_layout.addStretch()
        top_layout.addWidget(self.gpu_serialize_check)
        top_layout.addWidget(self.concurrent_label)
        top_layout.addWidget(self.concurrent_spin)
        top_layout.addWidget(self.start_all_btn)

        # GPU 并发警告提示
        self.gpu_warning_label = CaptionLabel("", self)
        self.gpu_warning_label.setStyleSheet("color: #D97706; font-size: 12px; padding-left: 2px;")
        self.gpu_warning_label.hide()

        # 创建任务表格（保留前 3 列索引以兼容既有逻辑与测试）
        self.task_table = TableWidget()
        self.task_table.setColumnCount(4)
        self.task_table.setHorizontalHeaderLabels(
            [self.tr("文件名称"), self.tr("进度"), self.tr("状态"), self.tr("操作")]
        )

        # 设置表格样式
        self.task_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.task_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Fixed)
        self.task_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Fixed)
        self.task_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Fixed)
        self.task_table.setColumnWidth(1, 230)  # 进度条列宽
        self.task_table.setColumnWidth(2, 160)  # 状态列宽
        self.task_table.setColumnWidth(3, 96)  # 操作列宽

        # 设置行高
        self.task_table.verticalHeader().setDefaultSectionSize(40)  # 设置默认行高

        # 设置表格边框
        self.task_table.setBorderVisible(True)
        self.task_table.setBorderRadius(12)

        # 设置表格不可编辑
        self.task_table.setEditTriggers(QTableWidget.NoEditTriggers)

        # 支持多选整行，便于批量启动选中的任务
        self.task_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.task_table.setSelectionMode(QAbstractItemView.ExtendedSelection)

        # 设置表格大小策略
        self.task_table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.task_table.setMinimumHeight(300)  # 设置最小高度

        # 连接双击信号
        self.task_table.doubleClicked.connect(self.on_table_double_clicked)

        # 添加到主布局
        main_layout.addLayout(top_layout)
        main_layout.addWidget(self.gpu_warning_label)
        main_layout.addWidget(self.task_table)

        # 连接信号
        self.add_file_btn.clicked.connect(self.on_add_file_clicked)
        self.start_all_btn.clicked.connect(self.start_all_tasks)
        self.retry_failed_btn.clicked.connect(self.retry_failed_tasks)
        self.clear_btn.clicked.connect(self.clear_tasks)
        self.task_type_combo.currentTextChanged.connect(self.on_task_type_changed)
        self.concurrent_spin.valueChanged.connect(self.on_concurrent_changed)
        self.gpu_serialize_check.stateChanged.connect(self._on_gpu_serialize_changed)
        signalBus.config_summary_changed.connect(self._update_gpu_warning)
        signalBus.transcription_model_changed.connect(
            lambda _m: self._update_gpu_warning()
        )
        self._update_gpu_warning()

    def setup_connections(self):
        # 批处理线程信号连接
        self.batch_thread.task_progress.connect(self.update_task_progress)
        self.batch_thread.task_error.connect(self.on_task_error)
        self.batch_thread.task_completed.connect(self.on_task_completed)

        # 表格右键菜单
        self.task_table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.task_table.customContextMenuRequested.connect(self.show_context_menu)

    def _current_task_type(self) -> BatchTaskType:
        data = self.task_type_combo.currentData()
        if isinstance(data, BatchTaskType):
            return data
        text = self.task_type_combo.currentText()
        for task_type in BatchTaskType:
            if text in (task_type.value, self.tr(task_type.value)):
                return task_type
        return BatchTaskType(text)

    def _set_task_status_item(self, item: QTableWidgetItem, status: BatchTaskStatus):
        item.setData(Qt.UserRole, status)
        item.setText(self.tr(str(status)))

    def _is_row_status(self, row: int, *statuses: BatchTaskStatus) -> bool:
        item = self.task_table.item(row, 2)
        if not item:
            return False
        role_data = item.data(Qt.UserRole)
        if isinstance(role_data, BatchTaskStatus):
            return role_data in statuses
        text = item.text()
        return any(text in (str(s), self.tr(str(s))) for s in statuses)

    def on_add_file_clicked(self):
        task_type = self._current_task_type()
        file_filter = ""
        if task_type in [
            BatchTaskType.TRANSCRIBE,
            BatchTaskType.TRANS_SUB,
            BatchTaskType.FULL_PROCESS,
        ]:
            # 获取所有支持的音视频格式
            audio_formats = [f"*.{fmt.value}" for fmt in SupportedAudioFormats]
            video_formats = [f"*.{fmt.value}" for fmt in SupportedVideoFormats]
            formats = audio_formats + video_formats
            file_filter = f"{self.tr('音视频文件')} ({' '.join(formats)})"
        elif task_type == BatchTaskType.SUBTITLE:
            # 获取所有支持的字幕格式
            subtitle_formats = [f"*.{fmt.value}" for fmt in SupportedSubtitleFormats]
            file_filter = f"{self.tr('字幕文件')} ({' '.join(subtitle_formats)})"

        files, _ = QFileDialog.getOpenFileNames(self, self.tr("选择文件"), "", file_filter)
        if files:
            self.add_files(files)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.accept()
        else:
            event.ignore()

    def dropEvent(self, event):
        files = [url.toLocalFile() for url in event.mimeData().urls()]
        self.add_files(files)

    def add_files(self, file_paths):
        task_type = self._current_task_type()

        # 检查文件是否存在并收集不存在的文件
        non_existent_files = []
        valid_files = []
        for file_path in file_paths:
            if not os.path.exists(file_path):
                non_existent_files.append(os.path.basename(file_path))
            else:
                valid_files.append(file_path)

        # 如果有不存在的文件，显示警告
        if non_existent_files:
            InfoBar.warning(
                title=self.tr("文件不存在"),
                content=self.tr("以下文件不存在：") + f"\n{', '.join(non_existent_files)}",
                duration=3000,
                position=InfoBarPosition.TOP,
                parent=self,
            )

        # 如果没有有效文件，直接返回
        if not valid_files:
            return

        # 对有效文件按文件名排序
        valid_files.sort(key=lambda x: os.path.basename(x).lower())

        # 如果表格为空，自动检测文件类型并设置任务类型
        if self.task_table.rowCount() == 0 and self.task_type_combo.currentIndex() == 0:
            first_file = valid_files[0].lower()
            is_subtitle = any(
                first_file.endswith(f".{fmt.value}") for fmt in SupportedSubtitleFormats
            )
            is_media = any(
                first_file.endswith(f".{fmt.value}") for fmt in SupportedAudioFormats
            ) or any(
                first_file.endswith(f".{fmt.value}") for fmt in SupportedVideoFormats
            )
            if is_subtitle:
                self.task_type_combo.setCurrentIndex(
                    list(BatchTaskType).index(BatchTaskType.SUBTITLE)
                )
                task_type = BatchTaskType.SUBTITLE
            # elif is_media:
            #     self.task_type_combo.setCurrentText(str(BatchTaskType.FULL_PROCESS))
            #     task_type = BatchTaskType.FULL_PROCESS

        # 过滤文件类型
        valid_files = self.filter_files(valid_files, task_type)

        if not valid_files:
            InfoBar.warning(
                title=self.tr("无效文件"),
                content=self.tr("请选择正确的文件类型"),
                duration=3000,
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return

        for file_path in valid_files:
            # 检查是否已存在相同任务
            exists = False
            for row in range(self.task_table.rowCount()):
                if self.task_table.item(row, 0).toolTip() == file_path:
                    exists = True
                    InfoBar.warning(
                        title=self.tr("任务已存在"),
                        content=self.tr("任务已存在"),
                        duration=2000,
                        position=InfoBarPosition.TOP_RIGHT,
                        parent=self,
                    )
                    break

            if not exists:
                self.add_task_to_table(file_path)

    def filter_files(self, file_paths, task_type: BatchTaskType):
        valid_extensions = {}

        # 根据任务类型设置有效的扩展名
        if task_type in [
            BatchTaskType.TRANSCRIBE,
            BatchTaskType.TRANS_SUB,
            BatchTaskType.FULL_PROCESS,
        ]:
            valid_extensions = {f".{fmt.value}" for fmt in SupportedAudioFormats} | {
                f".{fmt.value}" for fmt in SupportedVideoFormats
            }
        elif task_type == BatchTaskType.SUBTITLE:
            valid_extensions = {f".{fmt.value}" for fmt in SupportedSubtitleFormats}

        return [
            f
            for f in file_paths
            if any(f.lower().endswith(ext) for ext in valid_extensions)
        ]

    def add_task_to_table(self, file_path):
        row = self.task_table.rowCount()
        self.task_table.insertRow(row)

        # 文件名
        file_name = QTableWidgetItem(os.path.basename(file_path))
        file_name.setToolTip(file_path)
        self.task_table.setItem(row, 0, file_name)

        # 进度条
        progress_bar = ProgressBar()
        progress_bar.setRange(0, 100)
        progress_bar.setValue(0)
        progress_bar.setFixedHeight(18)
        self.task_table.setCellWidget(row, 1, progress_bar)

        # 状态
        status = QTableWidgetItem()
        self._set_task_status_item(status, BatchTaskStatus.WAITING)
        status.setTextAlignment(Qt.AlignCenter)
        status.setForeground(Qt.gray)  # 设置字体颜色为灰色
        font = QFont()
        font.setBold(True)
        status.setFont(font)
        self.task_table.setItem(row, 2, status)

        # 操作列（重试 + 打开输出文件夹）
        actions_widget = QWidget(self.task_table)
        actions_layout = QHBoxLayout(actions_widget)
        actions_layout.setContentsMargins(4, 2, 4, 2)
        actions_layout.setSpacing(4)
        actions_layout.setAlignment(Qt.AlignCenter)

        retry_btn = TransparentToolButton(FIF.SYNC, actions_widget)
        retry_btn.setFixedSize(28, 28)
        retry_btn.setToolTip(self.tr("重启"))
        retry_btn.setEnabled(False)
        retry_btn.clicked.connect(lambda _checked=False, fp=file_path: self.restart_task(fp))

        folder_btn = TransparentToolButton(FIF.FOLDER, actions_widget)
        folder_btn.setFixedSize(28, 28)
        folder_btn.setToolTip(self.tr("打开输出文件夹"))
        folder_btn.clicked.connect(lambda _checked=False, fp=file_path: self.open_output_folder(fp))

        actions_layout.addWidget(retry_btn)
        actions_layout.addWidget(folder_btn)
        self.task_table.setCellWidget(row, 3, actions_widget)
        self._update_retry_failed_button()

    def _set_row_retry_enabled(self, row: int, enabled: bool):
        widget = self.task_table.cellWidget(row, 3)
        if widget is None:
            return
        btns = widget.findChildren(TransparentToolButton)
        if btns:
            btns[0].setEnabled(bool(enabled))

    def _update_retry_failed_button(self):
        has_failed = any(
            self._is_row_status(r, BatchTaskStatus.FAILED)
            for r in range(self.task_table.rowCount())
        )
        self.retry_failed_btn.setEnabled(has_failed)

    def _uses_local_gpu_asr(self) -> bool:
        try:
            task_type = self._current_task_type()
        except Exception:
            task_type = BatchTaskType.FULL_PROCESS
        if task_type == BatchTaskType.SUBTITLE:
            return False
        if cfg.transcribe_model.value == TranscribeModelEnum.CRISP_ASR:
            return bool(cfg.crisp_asr_use_gpu.value)
        if cfg.transcribe_model.value == TranscribeModelEnum.FASTER_WHISPER:
            return str(cfg.faster_whisper_device.value or "").lower() == "cuda"
        return False

    def _update_gpu_warning(self):
        if (
            self.concurrent_spin.value() > 1
            and not self.gpu_serialize_check.isChecked()
            and self._uses_local_gpu_asr()
        ):
            self.gpu_warning_label.setText(
                self.tr("⚠ 当前并发数 > 1 且未开启 GPU 转录串行，多条本地 GPU 模型同时运行可能导致显存不足 (OOM)。")
            )
            self.gpu_warning_label.show()
        else:
            self.gpu_warning_label.hide()

    def _on_gpu_serialize_changed(self, _state: int):
        enabled = self.gpu_serialize_check.isChecked()
        self.batch_thread.set_serialize_gpu_asr(enabled)
        self._update_gpu_warning()

    def _show_error_dialog(self, file_path: str, error_text: str):
        w = MessageBox(
            self.tr("错误详情"),
            f"{os.path.basename(file_path)}\n\n{error_text}",
            self.window() or self,
        )
        w.cancelButton.hide()
        w.exec_()

    def show_context_menu(self, pos):
        row = self.task_table.rowAt(pos.y())
        if row < 0:
            return

        menu = RoundMenu(parent=self)
        file_path = self.task_table.item(row, 0).toolTip()
        selected_rows = self.get_selected_rows()
        use_selected_rows = len(selected_rows) > 1 and row in selected_rows
        selected_waiting_file_paths = self.get_selected_waiting_file_paths()

        start_action = Action(FIF.PLAY, self.tr("开始"))
        if use_selected_rows:
            start_action.triggered.connect(self.start_selected_tasks)
        else:
            start_action.triggered.connect(lambda: self.start_task(file_path))
        menu.addAction(start_action)

        restart_action = Action(FIF.SYNC, self.tr("重启"))
        if use_selected_rows:
            restart_action.triggered.connect(self.restart_selected_tasks)
        else:
            restart_action.triggered.connect(lambda: self.restart_task(file_path))
        menu.addAction(restart_action)

        cancel_action = Action(FIF.CLOSE, self.tr("取消"))
        if use_selected_rows:
            cancel_action.triggered.connect(self.cancel_selected_tasks)
        else:
            cancel_action.triggered.connect(lambda: self.cancel_task(file_path))
        menu.addAction(cancel_action)

        menu.addSeparator()
        if not use_selected_rows and self._is_row_status(row, BatchTaskStatus.FAILED):
            full_err = self.task_table.item(row, 2).data(Qt.UserRole + 1) or self.task_table.item(row, 2).toolTip()
            if full_err:
                error_detail_action = Action(FIF.INFO, self.tr("查看错误详情"))
                error_detail_action.triggered.connect(
                    lambda: self._show_error_dialog(file_path, str(full_err))
                )
                menu.addAction(error_detail_action)

        open_folder_action = Action(FIF.FOLDER, self.tr("打开输出文件夹"))
        if use_selected_rows:
            open_folder_action.triggered.connect(self.open_selected_output_folders)
        else:
            open_folder_action.triggered.connect(lambda: self.open_output_folder(file_path))
        menu.addAction(open_folder_action)

        if use_selected_rows:
            start_action.setEnabled(len(selected_waiting_file_paths) > 0)
            restart_action.setEnabled(
                len(self.get_selected_restartable_file_paths()) > 0
            )
        elif not self._is_row_status(row, BatchTaskStatus.WAITING):
            start_action.setEnabled(False)

            if not self._is_row_status(
                row, BatchTaskStatus.COMPLETED, BatchTaskStatus.FAILED
            ):
                restart_action.setEnabled(False)

        menu.exec_(self.task_table.viewport().mapToGlobal(pos))

    def open_output_folder(self, file_path: str):
        # 根据任务类型和文件路径确定输出文件夹
        task_type = self._current_task_type()
        file_dir = os.path.dirname(file_path)

        if task_type == BatchTaskType.FULL_PROCESS:
            # 对于全流程任务，输出在视频同目录下
            output_dir = file_dir
        else:
            # 其他任务输出在文件同目录下
            output_dir = file_dir

        # 打开文件夹
        QDesktopServices.openUrl(QUrl.fromLocalFile(output_dir))

    def update_task_progress(self, file_path: str, progress: int, status: str):
        for row in range(self.task_table.rowCount()):
            if self.task_table.item(row, 0).toolTip() == file_path:
                if self._is_row_status(
                    row, BatchTaskStatus.COMPLETED, BatchTaskStatus.FAILED
                ):
                    break
                # 更新进度条
                progress_bar = self.task_table.cellWidget(row, 1)
                progress_bar.setValue(progress)
                # 更新状态
                status_item = self.task_table.item(row, 2)
                status_item.setData(Qt.UserRole, BatchTaskStatus.RUNNING)
                status_item.setText(self.tr(status))
                break

    def on_task_error(self, file_path: str, error: str):
        for row in range(self.task_table.rowCount()):
            if self.task_table.item(row, 0).toolTip() == file_path:
                status_item = self.task_table.item(row, 2)
                self._set_task_status_item(status_item, BatchTaskStatus.FAILED)
                status_item.setForeground(QColor("#E81123"))
                status_item.setData(Qt.UserRole + 1, error)
                status_item.setToolTip(error)
                self._set_row_retry_enabled(row, True)
                break
        self._update_retry_failed_button()

    def on_task_completed(self, file_path: str):
        for row in range(self.task_table.rowCount()):
            if self.task_table.item(row, 0).toolTip() == file_path:
                status_item = self.task_table.item(row, 2)
                self._set_task_status_item(status_item, BatchTaskStatus.COMPLETED)
                status_item.setForeground(QColor("#13A10E"))
                self._set_row_retry_enabled(row, True)
                break
        self._update_retry_failed_button()

    def retry_failed_tasks(self):
        failed_paths = [
            self.task_table.item(row, 0).toolTip()
            for row in range(self.task_table.rowCount())
            if self._is_row_status(row, BatchTaskStatus.FAILED)
        ]
        if not failed_paths:
            return
        self._submit_tasks(failed_paths, restart=True)

    def start_all_tasks(self):
        # 检查是否有任务
        if self.task_table.rowCount() == 0:
            InfoBar.warning(
                title=self.tr("无任务"),
                content=self.tr("请先添加需要处理的文件"),
                duration=2000,
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return

        # 如果有选中行，优先处理选中的待处理任务
        selected_waiting_file_paths = self.get_selected_waiting_file_paths()
        if selected_waiting_file_paths:
            self.start_selected_tasks()
            return

        # 检查是否有等待处理的任务
        waiting_tasks = 0
        for row in range(self.task_table.rowCount()):
            if self._is_row_status(row, BatchTaskStatus.WAITING):
                waiting_tasks += 1

        if waiting_tasks == 0:
            InfoBar.warning(
                title=self.tr("无待处理任务"),
                content=self.tr("所有任务已经在处理或已完成"),
                duration=2000,
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return

        self._submit_tasks([
            self.task_table.item(row, 0).toolTip()
            for row in range(self.task_table.rowCount())
            if self._is_row_status(row, BatchTaskStatus.WAITING)
        ])

    def get_selected_rows(self):
        selected_indexes = self.task_table.selectionModel().selectedRows()
        return [index.row() for index in selected_indexes]

    def get_selected_file_paths(self):
        return [self.task_table.item(row, 0).toolTip() for row in self.get_selected_rows()]

    def get_selected_waiting_file_paths(self):
        selected_file_paths = []
        for row in self.get_selected_rows():
            if self._is_row_status(row, BatchTaskStatus.WAITING):
                selected_file_paths.append(self.task_table.item(row, 0).toolTip())
        return selected_file_paths

    def get_selected_restartable_file_paths(self):
        selected_file_paths = []
        for row in self.get_selected_rows():
            if self._is_row_status(
                row, BatchTaskStatus.COMPLETED, BatchTaskStatus.FAILED
            ):
                selected_file_paths.append(self.task_table.item(row, 0).toolTip())
        return selected_file_paths

    def start_selected_tasks(self):
        selected_file_paths = self.get_selected_waiting_file_paths()
        if not selected_file_paths:
            InfoBar.warning(
                title=self.tr("无待处理任务"),
                content=self.tr("选中的任务都已在处理或已完成"),
                duration=2000,
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return

        self._submit_tasks(selected_file_paths)

    def restart_selected_tasks(self):
        selected_file_paths = self.get_selected_restartable_file_paths()
        if not selected_file_paths:
            InfoBar.warning(
                title=self.tr("无可重启任务"),
                content=self.tr("选中的任务中没有已完成或失败的任务"),
                duration=2000,
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return

        self._submit_tasks(selected_file_paths, restart=True)

    def cancel_selected_tasks(self):
        selected_file_paths = self.get_selected_file_paths()
        if not selected_file_paths:
            return

        for file_path in selected_file_paths:
            self.cancel_task(file_path)

    def open_selected_output_folders(self):
        selected_file_paths = self.get_selected_file_paths()
        if not selected_file_paths:
            return

        output_dirs = {
            os.path.dirname(file_path)
            for file_path in selected_file_paths
            if os.path.dirname(file_path)
        }
        for output_dir in output_dirs:
            QDesktopServices.openUrl(QUrl.fromLocalFile(output_dir))

    def start_task(self, file_path: str):
        self._submit_tasks([file_path])

    def restart_task(self, file_path: str):
        self._submit_tasks([file_path], restart=True)

    def _submit_tasks(self, file_paths, restart=False):
        """Confirm on the GUI thread before changing rows or enqueueing work."""
        combo_data = getattr(self.task_type_combo, "currentData", lambda: None)()
        if isinstance(combo_data, BatchTaskType):
            task_type = combo_data
        else:
            text = self.task_type_combo.currentText()
            task_type = next(
                (
                    t
                    for t in BatchTaskType
                    if text in (t.value, getattr(self, "tr", lambda s: s)(t.value))
                ),
                None,
            ) or BatchTaskType(text)
        tasks = []
        # Build all snapshots before a modal dialog can allow settings to change.
        for file_path in file_paths:
            transcribe_task = None
            if task_type != BatchTaskType.SUBTITLE:
                transcribe_task = TaskFactory.create_transcribe_task(
                    file_path, need_next_task=task_type != BatchTaskType.TRANSCRIBE
                )
            tasks.append(BatchTask(file_path, task_type, transcribe_task))
        for task in tasks:
            if task.transcribe_task and not ensure_crispasr_license(
                self, task.transcribe_task.transcribe_config
            ):
                return False

        for task in tasks:
            if restart:
                for row in range(self.task_table.rowCount()):
                    if self.task_table.item(row, 0).toolTip() == task.file_path:
                        self.task_table.cellWidget(row, 1).setValue(0)
                        item = self.task_table.item(row, 2)
                        item.setData(Qt.UserRole, BatchTaskStatus.WAITING)
                        item.setData(Qt.UserRole + 1, "")
                        item.setText(self.tr(str(BatchTaskStatus.WAITING)))
                        item.setToolTip("")
                        item.setForeground(Qt.gray)
                        self._set_row_retry_enabled(row, False)
                        break
            self.batch_thread.add_task(task)
        self._update_retry_failed_button()
        if tasks:
            InfoBar.success(
                title=self.tr("开始处理"),
                content=self.tr("开始处理 {0} 个任务").format(len(tasks)),
                duration=2000,
                position=InfoBarPosition.TOP,
                parent=self,
            )
        return True

    def cancel_task(self, file_path: str):
        self.batch_thread.stop_task(file_path)
        # 从表格中移除任务
        for row in range(self.task_table.rowCount()):
            if self.task_table.item(row, 0).toolTip() == file_path:
                self.task_table.removeRow(row)
                break

    def clear_tasks(self):
        self.batch_thread.stop_all()
        self.task_table.setRowCount(0)
        self._update_retry_failed_button()

    def on_concurrent_changed(self, value: int):
        """更新并行任务数量并持久化到配置。"""
        cfg.set(cfg.batch_concurrent_tasks, int(value))
        self.batch_thread.set_max_concurrent_tasks(int(value))
        self._update_gpu_warning()

    def on_task_type_changed(self, task_type):
        # 清空当前任务列表
        self.clear_tasks()
        self._update_gpu_warning()

    def closeEvent(self, event):
        self.batch_thread.stop_all()
        super().closeEvent(event)

    def on_table_double_clicked(self, index):
        """处理表格双击事件"""
        row = index.row()
        file_path = self.task_table.item(row, 0).toolTip()
        self.open_output_folder(file_path)
