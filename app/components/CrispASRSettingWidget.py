from pathlib import Path

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import QVBoxLayout, QWidget
from qfluentwidgets import ComboBox, ComboBoxSettingCard
from qfluentwidgets import FluentIcon as FIF
from qfluentwidgets import (
    ExpandGroupSettingCard,
    HyperlinkCard,
    InfoBar,
    PushSettingCard,
    SettingCard,
    SettingCardGroup,
    SingleDirectionScrollArea,
    SwitchSettingCard,
)

from app.common.config import cfg
from app.common.i18n import ui_text
from app.common.signal_bus import signalBus
from app.config import BIN_PATH
from app.core.bk_asr.crisp_asr_catalog import (
    CRISP_ASR_PROJECT_URL,
    CRISP_ASR_VAD_METHODS,
    CRISP_ASR_LID_METHODS,
    backend_options,
    model_options,
    get_language_codes,
    needs_lid_pre_step,
    resolve_model,
    supports_auto_lid,
)
from app.components.LineEditSettingCard import LineEditSettingCard
from app.core.bk_asr.crisp_asr_licenses import model_license
from app.core.bk_asr.crisp_asr_options import (
    ALIGNERS,
    ALIGNMENT_MODES,
    CHUNK_SECONDS_OPTIONS,
    ENGINE_FLAVORS,
    FREQUENCY_PENALTY_OPTIONS,
    HOTWORDS_BOOST_OPTIONS,
    JAV_TRANSLATION_STYLES,
    SEPARATION_BACKENDS,
    TRANSCRIPT_MODES,
)
from app.components.crisp_asr_license_dialog import ensure_crispasr_license
from app.core.entities import LANGUAGES, TranscribeConfig, TranscribeLanguageEnum, TranscribeModelEnum
from app.core.utils.logger import setup_logger

logger = setup_logger("crisp_asr_setting")

CRISP_ASR_BIN = Path(BIN_PATH) / "CrispASR" / "crispasr.exe"


class ComboSettingCard(SettingCard):
    """带下拉框的设置卡片（绑定到普通字符串 ConfigItem，支持动态选项）。

    与 qfluentwidgets 的 ComboBoxSettingCard 外观一致，但不要求 OptionsConfigItem，
    因此可用于选项随其他设置联动变化的场景（如随后端联动的模型列表）。
    """

    currentTextChanged = pyqtSignal(str)

    def __init__(self, config_item, icon, title, content=None, items=None, parent=None):
        super().__init__(icon, title, content, parent)
        self.config_item = config_item
        self.comboBox = ComboBox(self)
        self.hBoxLayout.addWidget(self.comboBox, 0, Qt.AlignRight)
        self.hBoxLayout.addSpacing(16)

        if items:
            self.set_items(items)
        self.comboBox.currentIndexChanged.connect(self._on_changed)

    def _on_changed(self, index):
        key = self.comboBox.itemData(index)
        if key:
            cfg.set(self.config_item, key)
            self.currentTextChanged.emit(key)

    def current_key(self):
        return self.comboBox.currentData() or ""

    def set_items(self, items, keep_saved=True):
        """重设下拉项；keep_saved 时尽量保持已保存值，否则选第一项并写回配置"""
        self.comboBox.blockSignals(True)
        self.comboBox.clear()
        saved = cfg.get(self.config_item) if keep_saved else ""
        selected = 0
        keys = [key for key, _ in items]
        for i, (key, label) in enumerate(items):
            self.comboBox.addItem(ui_text(label), userData=key)
            if saved in (key, label):
                saved = key
                selected = i
        if saved and saved not in keys:
            # Preserve unknown/removed selections rather than changing models.
            self.comboBox.addItem(ui_text("模型选择已失效，请重新选择；不会自动改用其他模型"), userData=saved)
            selected = self.comboBox.count() - 1
        self.comboBox.setCurrentIndex(selected)
        self.comboBox.blockSignals(False)
        if self.current_key():
            cfg.set(self.config_item, self.current_key())


# 语言标签（中/英文皆有）→ ISO 639-1 代码的反查表，用于将 catalog 里的语言代码
# 子集映射回 TranscribeLanguageEnum 成员。
_LABEL_TO_CODE = LANGUAGES


def _enum_members_for_codes(codes, include_auto: bool = False):
    """按 TranscribeLanguageEnum 原始顺序，筛出代码在 codes 中的成员。

    codes 为 None 表示不限制，返回完整枚举列表（含“自动检测”，因为不限制通常
    意味着该后端/模型支持多语言/自动识别）。codes 为具体列表时按 include_auto
    决定是否在结果最前面加入“自动检测”选项（仅当后端/模型具备原生 LID 能力时
    才应传 True，见 supports_auto_lid）。
    """
    if codes is None:
        return list(TranscribeLanguageEnum)
    code_set = set(codes)
    result = [
        member
        for member in TranscribeLanguageEnum
        if member is not TranscribeLanguageEnum.AUTO
        and _LABEL_TO_CODE.get(member.value) in code_set
    ]
    if not result:
        return list(TranscribeLanguageEnum)
    if include_auto:
        result.insert(0, TranscribeLanguageEnum.AUTO)
    return result


# “自动检测”在需要额外 LID 预处理步骤的后端上显示的专用文案，用于和原生自动
# 识别的“自动检测”区分开。具体能力由 CrispASR v0.8.61 runtime matrix 判定。
_AUTO_LID_PRE_STEP_LABEL = "自动检测 (LID 预处理)"


class LanguageComboSettingCard(ComboBoxSettingCard):
    """源语言设置卡：支持根据 ASR 后端/模型动态收窄可选语言子集。

    qfluentwidgets 的 ComboBoxSettingCard.optionToText 在构造时基于完整的
    configItem.options 一次性建立，没有官方方式隐藏子集且保留
    OptionsConfigItem/EnumSerializer 绑定；这里通过重建 comboBox 选项 +
    optionToText 字典来实现动态收窄，同时仍写回同一个 OptionsConfigItem。
    """

    def set_items(self, members, keep_saved=True, auto_label: "str | None" = None):
        """重设可选语言枚举成员列表。

        keep_saved 为 True 且已保存值在新子集中时保留原值，否则回退到子集
        第一项并写回配置（与 ComboSettingCard.set_items 行为一致）。auto_label 不为
        None 时覆盖 AUTO 成员在下拉中展示的文本（但仍写入同一 configItem 值），
        用于区分“原生自动识别”与“LID 预处理”两种自动检测场景。
        """
        if not members:
            members = list(TranscribeLanguageEnum)

        texts = [ui_text(member.value) for member in members]
        if auto_label and TranscribeLanguageEnum.AUTO in members:
            idx = members.index(TranscribeLanguageEnum.AUTO)
            texts[idx] = auto_label
        self.optionToText = {o: t for o, t in zip(members, texts)}

        saved = cfg.get(self.configItem)
        if not (keep_saved and saved in members):
            saved = members[0]
            cfg.set(self.configItem, saved)

        self.comboBox.blockSignals(True)
        self.comboBox.clear()
        for text, option in zip(texts, members):
            self.comboBox.addItem(text, userData=option)
        self.comboBox.setCurrentText(self.optionToText[saved])
        self.comboBox.blockSignals(False)


class KeyedComboSettingCard(SettingCard):
    """Persist stable option IDs, not translated display labels."""

    changed = pyqtSignal(str)

    def __init__(self, config_item, title, content, options, parent):
        super().__init__(FIF.SETTING, title, content, parent)
        self.config_item = config_item
        self.comboBox = ComboBox(self)
        for key, label in options.items():
            self.comboBox.addItem(ui_text(label), userData=key)
        saved = cfg.get(config_item)
        keys = list(options)
        self.comboBox.setCurrentIndex(keys.index(saved) if saved in keys else 0)
        self.hBoxLayout.addWidget(self.comboBox, 0, Qt.AlignRight)
        self.hBoxLayout.addSpacing(16)
        self.comboBox.currentIndexChanged.connect(self._changed)

    def _changed(self, index):
        key = self.comboBox.itemData(index)
        cfg.set(self.config_item, key)
        self.changed.emit(key)


class CrispASRSettingWidget(QWidget):
    """CrispASR 转录设置面板（多后端 ASR 引擎）。

    UI 与其他转录后端保持一致：后端引擎下拉、随后端联动的模型下拉、源语言、
    VAD 切片开关、VAD 方法下拉，以及引擎状态卡片。
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setup_ui()
        self._init_values()
        self._connect_signals()

    def setup_ui(self):
        self.main_layout = QVBoxLayout(self)

        # 单向滚动区域和容器
        self.scrollArea = SingleDirectionScrollArea(orient=Qt.Vertical, parent=self)
        self.scrollArea.setStyleSheet(
            "QScrollArea{background: transparent; border: none}"
        )
        self.container = QWidget(self)
        self.container.setStyleSheet("QWidget{background: transparent}")
        self.containerLayout = QVBoxLayout(self.container)

        # ---------------- 分组：JAV 专用 / 核心 / 预处理 / 高级折叠 ----------------
        self.jav_group = SettingCardGroup(self.tr("日文 JAV 专用模式"), self.container)
        self.core_group = SettingCardGroup(self.tr("核心模型与语言"), self.container)
        # 保留旧属性别名，兼容既有引用与测试
        self.setting_group = self.core_group
        self.preprocess_group = SettingCardGroup(self.tr("音频预处理"), self.container)
        self.advanced_group = SettingCardGroup(self.tr("高级与引擎设置"), self.container)
        self.advanced_expand_card = ExpandGroupSettingCard(
            FIF.SETTING,
            self.tr("高级解码、对齐与引擎选项"),
            self.tr("展开调整 GPU/引擎版本、热词、对齐、防重复惩罚与分块长度"),
            self.advanced_group,
        )

        # 日文 JAV 专用模式
        self.jav_mode_card = SwitchSettingCard(
            FIF.VIDEO,
            self.tr("日文 JAV 专用模式"),
            self.tr("专为日语 JAV 优化：锁定日语、改用日文规则分句 + 双人对话合并 + 跳过 LLM 分段与强制对齐"),
            cfg.crisp_asr_jav_mode,
            self.jav_group,
        )
        self.jav_preset_card = PushSettingCard(
            self.tr("套用推荐配置"),
            FIF.PLAY,
            self.tr("一键套用 JAV 推荐配置"),
            self.tr("自动设为 MOSS-Transcribe-Diarize-JA-NSFW (BF16 + mmproj) + 日语 + 原生时间戳 + 过滤喘息"),
            parent=self.jav_group,
        )
        self.jav_preset_card.clicked.connect(self._apply_jav_preset)
        self.jav_filter_vocalisations_card = SwitchSettingCard(
            FIF.FILTER,
            self.tr("过滤纯喘息 / 语气词"),
            self.tr("移除连续纯喘息刷屏（保留疑问句、笑声与正常应答）"),
            cfg.crisp_asr_jav_filter_vocalisations,
            self.jav_group,
        )
        self.jav_style_card = KeyedComboSettingCard(
            cfg.crisp_asr_jav_translation_style,
            self.tr("JAV 翻译风格提示"),
            self.tr("翻译时附加的日语成人对话口吻提示（可选择关闭）"),
            JAV_TRANSLATION_STYLES,
            self.jav_group,
        )

        # 后端引擎选择（识别架构）
        self.backend_card = ComboSettingCard(
            cfg.crisp_asr_backend,
            FIF.ROBOT,
            self.tr("后端引擎"),
            self.tr("选择 CrispASR 后端（识别架构）"),
            backend_options(),
            self.core_group,
        )

        # 模型选择（随后端联动）
        self.model_card = ComboSettingCard(
            cfg.crisp_asr_model,
            FIF.DOWNLOAD,
            self.tr("模型"),
            self.tr("该后端可用的模型，标“自动下载”的会在首次运行时下载"),
            [],  # 初始为空，根据后端动态填充
            self.core_group,
        )

        # 源语言（随后端/模型联动，仅展示该组合实际支持的语言子集）
        self.language_card = LanguageComboSettingCard(
            cfg.transcribe_language,
            FIF.LANGUAGE,
            self.tr("源语言"),
            self.tr("音视频中说话的语言；保留已保存的选择，可选项随所选模型变化"),
            [language.value for language in TranscribeLanguageEnum],
            self.core_group,
        )
        self.language_card.comboBox.setMaxVisibleItems(6)

        # LID 预处理方法（仅当后端无原生 LID 能力且选择了“自动检测”时可用）
        self.lid_method_card = ComboSettingCard(
            cfg.crisp_asr_lid_method,
            FIF.ROBOT,
            self.tr("LID 预处理模型"),
            self.tr(
                "该后端无原生语种识别能力，需额外模型先检测语种再转录，默认 ECAPA"
            ),
            [(m["value"], m["label"]) for m in CRISP_ASR_LID_METHODS],
            self.core_group,
        )

        # VAD 切片开关
        self._default_vad_desc = self.tr("使用语音活动检测切分长音频，长视频强烈建议开启")
        self.vad_card = SwitchSettingCard(
            FIF.CHECKBOX,
            self.tr("VAD 切片"),
            self._default_vad_desc,
            cfg.crisp_asr_use_vad,
            self.preprocess_group,
        )

        # VAD 方法
        self.vad_method_card = ComboSettingCard(
            cfg.crisp_asr_vad_method,
            FIF.VOLUME,
            self.tr("VAD 方法"),
            self.tr(
                "选择语音活动检测模型，默认 Silero；"
                "Whisper-VAD ASMR 为实验性模型"
            ),
            [(m["value"], m["label"]) for m in CRISP_ASR_VAD_METHODS],
            self.preprocess_group,
        )

        # 引擎状态 / 项目主页
        engine_ok = CRISP_ASR_BIN.exists()
        engine_desc = (
            self.tr("已检测到 crispasr 引擎，模型将在首次使用时自动下载")
            if engine_ok
            else self.tr("引擎与模型将在开始转录时自动下载，无需手动安装")
        )
        self.engine_card = HyperlinkCard(
            CRISP_ASR_PROJECT_URL,
            self.tr("项目主页"),
            FIF.GLOBE,
            self.tr("CrispASR 引擎"),
            engine_desc,
            self.advanced_expand_card,
        )

        self.license_card = PushSettingCard(
            self.tr("查看并确认授权"), FIF.INFO, self.tr("模型授权"),
            self.tr("部分模型需要明确同意授权条款后才能使用"), parent=self.core_group,
        )
        self.license_card.clicked.connect(self._confirm_license)

        self.gpu_card = SwitchSettingCard(
            FIF.CHECKBOX, self.tr("GPU 加速"),
            self.tr("关闭时改用 CPU-only 引擎（包括对齐）；CPU/Legacy 引擎始终关闭 GPU"),
            cfg.crisp_asr_use_gpu, self.advanced_expand_card,
        )
        self.flavor_card = KeyedComboSettingCard(
            cfg.crisp_asr_engine_flavor, self.tr("运算引擎版本"),
            self.tr("CUDA 包自带运行库；GPU 包也需要 AVX2 CPU。Vulkan 需 1.2 驱动及 16 位存储支持"),
            ENGINE_FLAVORS, self.advanced_expand_card,
        )
        self.alignment_card = KeyedComboSettingCard(
            cfg.crisp_asr_alignment_mode, self.tr("时间戳对齐"),
            self.tr("默认不改变引擎行为；补充模式仅适用于支持 CTC 对齐的后端，强制模式重新对齐"),
            ALIGNMENT_MODES, self.advanced_expand_card,
        )
        self.aligner_card = KeyedComboSettingCard(
            cfg.crisp_asr_aligner, self.tr("对齐模型"),
            self.tr("首次使用会额外下载；单语模型须指定匹配源语言，Qwen3 对前置静音较敏感"),
            {key: value["label"] for key, value in ALIGNERS.items()}, self.advanced_expand_card,
        )
        self.word_card = SwitchSettingCard(
            FIF.CHECKBOX, self.tr("逐字时间戳输出"),
            self.tr("每词一个字幕块（中日文通常逐字）；缺少真实词级时间戳会报错，请选择合适的对齐模型"),
            cfg.crisp_asr_word_timestamps, self.advanced_expand_card,
        )
        self.separation_card = KeyedComboSettingCard(
            cfg.crisp_asr_separation_backend, self.tr("人声分离预处理"),
            self.tr("转录前先分离人声/降噪（BGM 较多或多人重叠时推荐；MT-Sidon 需非商用授权确认）"),
            SEPARATION_BACKENDS, self.preprocess_group,
        )
        self.transcript_mode_card = KeyedComboSettingCard(
            cfg.crisp_asr_transcript_mode, self.tr("转录风格 (Cohere 2)"),
            self.tr("仅适用于 Cohere Transcribe 2：逐字保留语气词或输出精简文本"),
            TRANSCRIPT_MODES, self.advanced_expand_card,
        )
        self.hotwords_card = LineEditSettingCard(
            cfg.crisp_asr_hotwords, FIF.EDIT, self.tr("热词增强"),
            self.tr("逗号分隔的专有名词或人名；Qwen3/VibeVoice 作为上下文注入，其他后端用于偏置"),
            self.tr("例如: 专有名词,人名,术语"), self.advanced_expand_card,
        )
        self.hotwords_boost_card = KeyedComboSettingCard(
            cfg.crisp_asr_hotwords_boost, self.tr("热词权重"),
            self.tr("控制热词偏置强度（仅对 --hotwords 后端生效）"),
            HOTWORDS_BOOST_OPTIONS, self.advanced_expand_card,
        )
        self.no_speaker_labels_card = SwitchSettingCard(
            FIF.CHECKBOX, self.tr("隐藏说话人标签"),
            self.tr("输出字幕时移除 (speaker N) 标签（保留说话人分离本身）"),
            cfg.crisp_asr_no_speaker_labels, self.advanced_expand_card,
        )
        self.freq_penalty_card = KeyedComboSettingCard(
            cfg.crisp_asr_frequency_penalty, self.tr("防重复惩罚"),
            self.tr("惩罚自回归模型重复生成相同词句（长音频出现循环时可适当提高）"),
            FREQUENCY_PENALTY_OPTIONS, self.advanced_expand_card,
        )
        self.chunk_seconds_card = KeyedComboSettingCard(
            cfg.crisp_asr_chunk_seconds, self.tr("无 VAD 分块时长"),
            self.tr("关闭 VAD 时的回退分块长度（秒）"),
            CHUNK_SECONDS_OPTIONS, self.advanced_expand_card,
        )

        # 添加卡片到分组
        for card in (
            self.jav_mode_card,
            self.jav_preset_card,
            self.jav_filter_vocalisations_card,
            self.jav_style_card,
        ):
            self.jav_group.addSettingCard(card)

        for card in (
            self.backend_card,
            self.model_card,
            self.license_card,
            self.language_card,
            self.lid_method_card,
        ):
            self.core_group.addSettingCard(card)

        for card in (
            self.vad_card,
            self.vad_method_card,
            self.separation_card,
        ):
            self.preprocess_group.addSettingCard(card)

        for card in (
            self.gpu_card,
            self.flavor_card,
            self.transcript_mode_card,
            self.hotwords_card,
            self.hotwords_boost_card,
            self.no_speaker_labels_card,
            self.freq_penalty_card,
            self.chunk_seconds_card,
            self.alignment_card,
            self.aligner_card,
            self.word_card,
            self.engine_card,
        ):
            self.advanced_expand_card.addGroupWidget(card)
        self.advanced_expand_card.setExpand(False)
        self.advanced_group.addSettingCard(self.advanced_expand_card)

        self.containerLayout.setSpacing(16)
        self.containerLayout.addWidget(self.jav_group)
        self.containerLayout.addWidget(self.core_group)
        self.containerLayout.addWidget(self.preprocess_group)
        self.containerLayout.addWidget(self.advanced_group)
        self.containerLayout.addStretch(1)

        # 最小宽度
        self.backend_card.comboBox.setMinimumWidth(260)
        self.model_card.comboBox.setMinimumWidth(260)
        self.language_card.comboBox.setMinimumWidth(200)
        self.lid_method_card.comboBox.setMinimumWidth(220)
        self.vad_method_card.comboBox.setMinimumWidth(260)
        self.separation_card.comboBox.setMinimumWidth(260)
        self.transcript_mode_card.comboBox.setMinimumWidth(240)
        self.jav_style_card.comboBox.setMinimumWidth(260)

        self.scrollArea.setWidget(self.container)
        self.scrollArea.setWidgetResizable(True)
        self.main_layout.addWidget(self.scrollArea)

    def _init_values(self):
        """初始化下拉框默认值与联动状态"""
        saved_backend = self.backend_card.current_key()
        self.model_card.set_items(model_options(saved_backend), keep_saved=True)
        saved_model = self.model_card.current_key()
        self._refresh_language_and_lid(saved_backend, saved_model, keep_saved=True)

        # VAD 方法可用性随 VAD 开关联动
        self._on_vad_toggled(cfg.crisp_asr_use_vad.value)
        self._on_alignment_changed(cfg.crisp_asr_alignment_mode.value)
        self._on_flavor_changed(cfg.crisp_asr_engine_flavor.value)
        self._on_jav_mode_toggled(cfg.crisp_asr_jav_mode.value)

    def _connect_signals(self):
        """连接信号"""
        self.backend_card.currentTextChanged.connect(self._on_backend_changed)
        self.model_card.currentTextChanged.connect(self._on_model_changed)
        # 注意：连接 currentIndexChanged 而非 currentTextChanged。qfluentwidgets 的
        # ComboBoxBase.setCurrentIndex 先 emit currentTextChanged 再 emit
        # currentIndexChanged，而 ComboBoxSettingCard._onCurrentIndexChanged（写入
        # qconfig 的那个方法）恰位于后者。若这里连接 currentTextChanged，
        # cfg.transcribe_language.value 在回调时还是上一个值，导致 LID 卡片
        # 启用状态慢一拍。
        self.language_card.comboBox.currentIndexChanged.connect(self._on_language_changed)
        self.vad_card.checkedChanged.connect(self._on_vad_toggled)
        self.alignment_card.changed.connect(self._on_alignment_changed)
        self.flavor_card.changed.connect(self._on_flavor_changed)
        self.separation_card.changed.connect(self._on_separation_changed)
        self.jav_mode_card.checkedChanged.connect(self._on_jav_mode_toggled)
        self.gpu_card.checkedChanged.connect(lambda _c: signalBus.config_summary_changed.emit())

    def _on_backend_changed(self, backend_label: str):
        """后端切换：刷新模型列表 + 语言列表（模型列表刷新会触发 _on_model_changed，
        但为避免时序问题这里也直接刷新一次语言列表，使用新后端的第一个模型）"""
        self.model_card.set_items(model_options(backend_label), keep_saved=False)
        model_label = self.model_card.current_key()
        self._refresh_language_and_lid(backend_label, model_label, keep_saved=False)
        signalBus.config_summary_changed.emit()

    def _on_model_changed(self, model_label: str):
        """模型切换：刷新语言列表（同一后端下不同模型支持的语言可能不同）"""
        backend_label = self.backend_card.current_key()
        self._refresh_language_and_lid(backend_label, model_label, keep_saved=True)
        signalBus.config_summary_changed.emit()

    def _on_language_changed(self, _index: int):
        """源语言切换：刷新 LID 预处理卡片可用性（只有选中“自动检测”且
        当前后端/模型需要 LID 预处理时才启用）。

        接收 currentIndexChanged 的 index 参数仅用于触发回调，实际判断直接读
        comboBox.itemData(index) 获取刚刚选中的枚举成员，而不依赖
        cfg.transcribe_language.value（它会在 ComboBoxSettingCard._onCurrentIndexChanged
        写入后才更新，与本回调的触发顺序存在竞态风险）。"""
        backend_label = self.backend_card.current_key()
        model_label = self.model_card.current_key()
        selected = self.language_card.comboBox.itemData(_index)
        self._update_lid_card_enabled(backend_label, model_label, selected_language=selected)
        signalBus.config_summary_changed.emit()

    def _language_members_for(self, backend_label: str, model_label: str):
        """根据后端标签 + 模型标签，解析出应展示的 TranscribeLanguageEnum 子集。

        若该后端/模型具备原生语种自动识别（native audio-LID）能力，或需要额外 LID
        预处理步骤才能实现自动检测，
        在列表最前面加入“自动检测”选项（对应 CrispASR 的 -l auto）。
        """
        codes = get_language_codes(backend_label, model_label or None)
        include_auto = supports_auto_lid(backend_label, model_label or None) or needs_lid_pre_step(
            backend_label, model_label or None
        )
        return _enum_members_for_codes(codes, include_auto=include_auto)

    def _refresh_language_and_lid(self, backend_label: str, model_label: str, keep_saved: bool):
        """刷新语言下拉（若需 LID 预处理则自动检测选项显示为“自动检测 (LID 预处理)”），
        并同步刷新 LID 卡片可用性。"""
        try:
            backend, model = resolve_model(backend_label, model_label)
        except ValueError:
            self.license_card.setContent(ui_text("模型选择已失效，请重新选择；不会自动改用其他模型"))
            self.license_card.setEnabled(False)
            self.license_card.setVisible(True)
            return
        license = model_license(backend, model)
        sep_backend = cfg.crisp_asr_separation_backend.value or "none"
        sep_license = model_license(sep_backend, "auto") if sep_backend != "none" else None
        notices = []
        if license:
            notices.append(ui_text(license.notice))
        if sep_license:
            notices.append(ui_text(sep_license.notice))
        self.license_card.setContent(
            " | ".join(notices) if notices else self.tr("此模型没有额外的应用内授权确认；仍须遵守模型条款")
        )
        self.license_card.setEnabled(bool(notices))
        self.license_card.setVisible(bool(notices))
        self.transcript_mode_card.setEnabled(backend == "cohere_v2")
        self._update_backend_capabilities(backend, model)
        members = self._language_members_for(backend_label, model_label)
        auto_label = (
            self.tr(_AUTO_LID_PRE_STEP_LABEL)
            if needs_lid_pre_step(backend_label, model_label or None)
            else None
        )
        self.language_card.set_items(members, keep_saved=keep_saved, auto_label=auto_label)
        self._update_lid_card_enabled(backend_label, model_label)

    def _update_backend_capabilities(self, backend: str, _model: str):
        """按所选后端禁用实际不会生效的选项，并给出明确说明。"""
        is_moss_ja_nsfw = backend == "moss-ja-nsfw"
        if is_moss_ja_nsfw:
            self.vad_card.setEnabled(False)
            self.vad_card.setContent(
                self.tr("当前模型（MOSS-JA-NSFW）内置 RMS 能量停顿分块，无需开启 VAD")
            )
            self.vad_method_card.setEnabled(False)
            self.chunk_seconds_card.setEnabled(False)
            self.freq_penalty_card.setEnabled(False)
            self.hotwords_boost_card.setEnabled(False)
        else:
            self.vad_card.setEnabled(True)
            self.vad_card.setContent(self._default_vad_desc)
            self.vad_method_card.setEnabled(bool(cfg.crisp_asr_use_vad.value))
            self.chunk_seconds_card.setEnabled(True)
            self.freq_penalty_card.setEnabled(True)
            self.hotwords_boost_card.setEnabled(True)

    def _update_lid_card_enabled(
        self, backend_label: str, model_label: str, selected_language=None
    ):
        """LID 预处理卡片仅在“该后端/模型需要 LID 预处理”且“当前选中自动检测”时可用，
        否则置灰（不隐藏，保持布局稳定）。

        selected_language 不为 None 时优先使用（由调用方直接从 comboBox.itemData
        读取，避免与 cfg.transcribe_language.value 的写入时序竞争）；否则回退读取
        cfg.transcribe_language.value（适用于调用方已确保配置已同步写入的场景，
        如 set_items 内部已先 cfg.set 再返回的路径）。
        """
        needs_pre_step = needs_lid_pre_step(backend_label, model_label or None)
        current = (
            selected_language if selected_language is not None else cfg.transcribe_language.value
        )
        is_auto = current is TranscribeLanguageEnum.AUTO
        self.lid_method_card.setEnabled(needs_pre_step and is_auto)

    def _on_vad_toggled(self, checked: bool):
        """VAD 开关联动 VAD 方法卡片可用性"""
        self.vad_method_card.setEnabled(bool(checked) and self.vad_card.isEnabled())

    def _confirm_license(self):
        config = TranscribeConfig(
            transcribe_model=TranscribeModelEnum.CRISP_ASR,
            crisp_asr_backend=self.backend_card.current_key(),
            crisp_asr_model=self.model_card.current_key(),
            crisp_asr_separation_backend=self.separation_card.comboBox.currentData() or "none",
        )
        ensure_crispasr_license(self, config)

    def _on_separation_changed(self, _backend):
        self._refresh_language_and_lid(
            self.backend_card.current_key(), self.model_card.current_key(), keep_saved=True
        )

    def _on_alignment_changed(self, mode):
        jav_on = bool(cfg.crisp_asr_jav_mode.value)
        self.aligner_card.setEnabled((not jav_on) and mode in ("fallback", "force"))

    def _on_jav_mode_toggled(self, checked: bool):
        checked = bool(checked)
        self.jav_filter_vocalisations_card.setEnabled(checked)
        self.jav_style_card.setEnabled(checked)
        self.alignment_card.setEnabled(not checked)
        self.word_card.setEnabled(not checked)
        self.aligner_card.setEnabled(
            (not checked) and cfg.crisp_asr_alignment_mode.value in ("fallback", "force")
        )
        signalBus.config_summary_changed.emit()

    @staticmethod
    def _select_combo_data(combo, value):
        idx = combo.findData(value)
        if idx >= 0:
            combo.blockSignals(True)
            combo.setCurrentIndex(idx)
            combo.blockSignals(False)

    def _apply_jav_preset(self):
        cfg.set(cfg.crisp_asr_jav_mode, True)
        cfg.set(cfg.crisp_asr_jav_filter_vocalisations, True)
        cfg.set(cfg.crisp_asr_backend, "moss-diarize")
        cfg.set(cfg.crisp_asr_model, "moss-ja-nsfw::MOSS-Transcribe-Diarize-JA-NSFW-BF16.gguf")
        cfg.set(cfg.transcribe_language, TranscribeLanguageEnum.JAPANESE)
        cfg.set(cfg.crisp_asr_use_vad, True)
        cfg.set(cfg.crisp_asr_vad_method, "firered")
        cfg.set(cfg.crisp_asr_separation_backend, "none")
        cfg.set(cfg.crisp_asr_alignment_mode, "native")
        cfg.set(cfg.crisp_asr_word_timestamps, False)
        cfg.set(cfg.crisp_asr_frequency_penalty, "0.2")

        self.jav_mode_card.setChecked(True)
        self.jav_filter_vocalisations_card.setChecked(True)
        self._select_combo_data(self.backend_card.comboBox, "moss-diarize")
        self.model_card.set_items(model_options("moss-diarize"), keep_saved=True)
        self._refresh_language_and_lid(
            "moss-diarize",
            "moss-ja-nsfw::MOSS-Transcribe-Diarize-JA-NSFW-BF16.gguf",
            keep_saved=True,
        )
        self.vad_card.setChecked(True)
        self._select_combo_data(self.vad_method_card.comboBox, "firered")
        self._select_combo_data(self.separation_card.comboBox, "none")
        self._select_combo_data(self.alignment_card.comboBox, "native")
        self.word_card.setChecked(False)
        self._select_combo_data(self.freq_penalty_card.comboBox, "0.2")
        self._on_vad_toggled(True)
        self._on_jav_mode_toggled(True)
        self._refresh_language_and_lid(
            "moss-diarize",
            "moss-ja-nsfw::MOSS-Transcribe-Diarize-JA-NSFW-BF16.gguf",
            keep_saved=True,
        )
        signalBus.config_summary_changed.emit()

        parent_win = self.window()
        if parent_win is not None and parent_win.isVisible():
            InfoBar.success(
                self.tr("已套用"),
                self.tr("已切换至日文 JAV 推荐配置（MOSS-Transcribe-Diarize-JA-NSFW BF16 + mmproj + 日语）"),
                parent=parent_win,
                duration=3500,
            )

    def _on_flavor_changed(self, flavor):
        self.gpu_card.setEnabled(flavor not in ("cpu", "cpu-legacy"))
