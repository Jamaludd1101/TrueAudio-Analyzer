from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from pathlib import Path

from core.analyzer import AnalysisStatus
from core.spectrogram import SpectrogramCanvas
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QGuiApplication, QPalette
from PyQt6.QtMultimedia import QMediaDevices
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QListView,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from utils.file_ops import STATUS_FOLDER_NAMES
from utils.i18n import SUPPORTED_LANGUAGES, TRANSLATIONS, tr

# Game-style quality presets: key -> (min_cutoff_khz, detect_hires, worker_threads)
DETECTION_PRESETS: dict[str, tuple[float, bool, int]] = {
    "Low": (19.5, False, 2),
    "Medium": (20.5, True, 4),
    "High": (21.5, True, 4),
}


def safe_default_worker_threads() -> int:
    return min(4, max(2, (os.cpu_count() or 4) // 2))


def _section_header(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setStyleSheet(
        "QLabel { border: none; background: transparent; color: #10B981; "
        "font-size: 11px; font-weight: 700; letter-spacing: 0.8px; "
        "padding-top: 8px; padding-bottom: 2px; }"
    )
    return lbl


def _setting_row(
    title: str,
    description: str,
    control: QWidget | QHBoxLayout,
    icon_glyph: str = "",
) -> QWidget:
    """Windows 11-style dark rounded settings card row."""
    card = QFrame()
    card.setObjectName("settingsCard")
    card.setStyleSheet(
        "QFrame#settingsCard { background-color: #1A1D24; border: 1px solid #2A2F3A; "
        "border-radius: 8px; }"
        "QFrame#settingsCard:hover { border-color: #374151; }"
    )
    outer = QHBoxLayout(card)
    outer.setContentsMargins(14, 12, 14, 12)
    outer.setSpacing(14)

    if icon_glyph:
        icon_lbl = QLabel(icon_glyph)
        icon_lbl.setFixedSize(28, 28)
        icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon_lbl.setStyleSheet(
            "QLabel { background-color: #232732; color: #10B981; "
            "border: 1px solid #2A2F3A; border-radius: 6px; "
            "font-size: 13px; font-weight: 700; }"
        )
        outer.addWidget(icon_lbl, 0, Qt.AlignmentFlag.AlignVCenter)

    left = QVBoxLayout()
    left.setContentsMargins(0, 0, 0, 0)
    left.setSpacing(2)

    title_lbl = QLabel(title)
    title_lbl.setStyleSheet(
        "QLabel { border: none; background: transparent; color: #F3F4F6; "
        "font-size: 12.5px; font-weight: 600; }"
    )
    desc_lbl = QLabel(description)
    desc_lbl.setWordWrap(True)
    desc_lbl.setStyleSheet(
        "QLabel { border: none; background: transparent; color: #9CA3AF; "
        "font-size: 11px; }"
    )
    left.addWidget(title_lbl)
    left.addWidget(desc_lbl)

    left_wrap = QWidget()
    left_wrap.setStyleSheet("QWidget { border: none; background: transparent; }")
    left_wrap.setLayout(left)
    left_wrap.setMinimumWidth(220)

    outer.addWidget(left_wrap, 1, Qt.AlignmentFlag.AlignVCenter)
    if isinstance(control, QWidget):
        outer.addWidget(control, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    else:
        ctrl_wrap = QWidget()
        ctrl_wrap.setStyleSheet("QWidget { border: none; background: transparent; }")
        ctrl_wrap.setLayout(control)
        ctrl_wrap.setMinimumWidth(250)
        outer.addWidget(ctrl_wrap, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    return card


def _divider() -> QFrame:
    line = QFrame()
    line.setFrameShape(QFrame.Shape.HLine)
    line.setStyleSheet(
        "QFrame { color: #2A2F3A; background: #2A2F3A; max-height: 1px; border: none; }"
    )
    return line


def chevron_icon_url() -> str:
    """Return a forward-slash file path to the chevron SVG for Qt QSS."""
    from utils.paths import get_resource_path
    svg = Path(get_resource_path("ui/chevron_down.svg"))
    if not svg.exists():
        svg = Path(__file__).resolve().parent / "chevron_down.svg"
    return svg.as_posix()


def style_combo_popup(
    combo: QComboBox, min_width: int = 220, max_width: int = 280
) -> None:
    """Force an opaque, high-contrast, non-clipped dropdown popup."""
    combo.setMinimumWidth(min_width)
    combo.setMaximumWidth(max_width)
    combo.setSizeAdjustPolicy(
        QComboBox.SizeAdjustPolicy.AdjustToContentsOnFirstShow
    )
    combo.setMaxVisibleItems(8)

    view = QListView(combo)
    view.setUniformItemSizes(True)
    view.setAlternatingRowColors(False)
    view.setSpacing(2)
    view.setAutoFillBackground(True)
    view.setFrameShape(QFrame.Shape.Box)
    view.setFrameShadow(QFrame.Shadow.Plain)
    view.setLineWidth(1)
    view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
    view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    view.setTextElideMode(Qt.TextElideMode.ElideRight)

    palette = view.palette()
    bg = QColor("#1F242D")
    fg = QColor("#F3F4F6")
    accent = QColor("#10B981")
    palette.setColor(QPalette.ColorRole.Base, bg)
    palette.setColor(QPalette.ColorRole.Window, bg)
    palette.setColor(QPalette.ColorRole.Text, fg)
    palette.setColor(QPalette.ColorRole.Highlight, accent)
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#121417"))
    view.setPalette(palette)

    view.setStyleSheet(
        """
        QListView {
            background-color: #1F242D;
            color: #F3F4F6;
            border: 1px solid #10B981;
            border-radius: 6px;
            padding: 4px;
            outline: 0;
        }
        QListView::item {
            background-color: #1F242D;
            color: #F3F4F6;
            min-height: 28px;
            padding: 4px 10px;
            border: none;
        }
        QListView::item:hover { background-color: #2A313D; }
        QListView::item:selected {
            background-color: #10B981;
            color: #121417;
            border-radius: 4px;
        }
        """
    )
    combo.setView(view)
    popup = view.window()
    popup.setWindowFlags(
        Qt.WindowType.Popup
        | Qt.WindowType.FramelessWindowHint
        | Qt.WindowType.NoDropShadowWindowHint
    )
    popup.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, False)
    popup.setAutoFillBackground(True)
    popup.setPalette(palette)
    combo.view().setMinimumWidth(min(max_width, max(min_width, combo.width())))
    combo.view().setMaximumWidth(max(max_width, 280))


def clamp_dialog_size(
    dialog: QDialog,
    default_width: int,
    default_height: int,
    minimum_width: int,
    minimum_height: int,
) -> None:
    """Keep dialogs inside 90% of the active screen and readable at 1280x720."""
    screen = QGuiApplication.primaryScreen()
    if screen is not None:
        available = screen.availableGeometry()
        max_width = max(480, int(available.width() * 0.90))
        max_height = max(420, int(available.height() * 0.90))
    else:
        max_width = default_width
        max_height = default_height

    width = min(default_width, max_width)
    height = min(default_height, max_height)
    dialog.setMinimumSize(min(minimum_width, width), min(minimum_height, height))
    dialog.resize(width, height)


class SettingsDialog(QDialog):
    def __init__(self, settings: dict, parent=None):
        super().__init__(parent)
        self._lang = settings.get("language", "English")
        self._applying_preset = False

        self.setWindowTitle(tr(self._lang, "dlg_settings_title"))
        clamp_dialog_size(self, 820, 680, 640, 480)
        chevron_url = chevron_icon_url()
        self.setStyleSheet(f"""
            QDialog {{ background-color: #121417; color: #F3F4F6; }}
            QLabel {{ border: none; background: transparent; color: #F3F4F6; }}
            QComboBox, QLineEdit, QSpinBox {{
                background-color: #13161C; color: #F3F4F6;
                border: 1px solid #374151; border-radius: 6px;
                padding: 6px 10px; min-height: 22px;
            }}
            QComboBox:hover, QLineEdit:hover, QSpinBox:hover {{ border-color: #4B5563; }}
            QComboBox:focus, QLineEdit:focus, QSpinBox:focus {{ border-color: #10B981; }}
            QComboBox {{
                background-color: #232833;
                border: 1px solid #3B4354;
                border-radius: 6px;
                padding: 6px 30px 6px 12px;
                color: #F3F4F6;
                min-height: 22px;
            }}
            QComboBox:hover {{ border-color: #10B981; background-color: #282E3B; }}
            QComboBox::drop-down {{
                subcontrol-origin: padding;
                subcontrol-position: top right;
                width: 26px;
                border-left: 1px solid #323947;
                border-top-right-radius: 6px;
                border-bottom-right-radius: 6px;
            }}
            QComboBox::down-arrow {{
                image: url("{chevron_url}");
                width: 12px;
                height: 12px;
            }}
            QComboBox QAbstractItemView {{
                background-color: #1F242D;
                color: #F3F4F6;
                border: 1px solid #10B981;
                selection-background-color: #10B981;
                selection-color: #0B0F0D;
                outline: 0;
            }}
            QCheckBox {{ color: #F3F4F6; spacing: 8px; border: none; background: transparent; }}
            QPushButton {{
                background-color: #262C38; color: #F3F4F6;
                border: 1px solid #3B4354; border-radius: 6px;
                padding: 6px 16px; min-width: 78px;
            }}
            QPushButton:hover {{ background-color: #313949; border-color: #10B981; }}
            QPushButton:pressed {{ background-color: #1E242E; }}
            QFrame#settingsCard QPushButton {{
                background-color: #262C38; color: #F3F4F6;
                border: 1px solid #3B4354; border-radius: 6px;
                padding: 6px 14px; font-weight: 500;
            }}
            QFrame#settingsCard QPushButton:hover {{
                background-color: #313949; border-color: #10B981; color: #FFFFFF;
            }}
            QScrollArea {{ border: none; background-color: #121417; }}
            """)

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(12)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget()
        body.setStyleSheet("QWidget { background-color: #121417; border: none; }")
        layout = QVBoxLayout(body)
        layout.setContentsMargins(4, 2, 12, 10)
        layout.setSpacing(14)

        # --- GENERAL ---
        layout.addWidget(_section_header(tr(self._lang, "sec_general")))

        self.language = QComboBox()
        self.language.addItems(list(SUPPORTED_LANGUAGES))
        self.language.setCurrentText(self._lang)
        style_combo_popup(self.language)
        self.language.currentTextChanged.connect(self._on_language_preview_changed)
        layout.addWidget(
            _setting_row(
                tr(self._lang, "lbl_language"),
                tr(self._lang, "desc_language"),
                self.language,
                "🌐",
            )
        )

        self.output_device = QComboBox()
        for device in QMediaDevices.audioOutputs():
            self.output_device.addItem(device.description(), device)
        style_combo_popup(self.output_device)
        if settings.get("audio_output"):
            idx = self.output_device.findText(settings["audio_output"])
            if idx >= 0:
                self.output_device.setCurrentIndex(idx)
        layout.addWidget(
            _setting_row(
                tr(self._lang, "lbl_output_device"),
                tr(self._lang, "desc_output_device"),
                self.output_device,
                "🔊",
            )
        )

        vol_row = QHBoxLayout()
        self.volume = QSlider(Qt.Orientation.Horizontal)
        self.volume.setRange(0, 100)
        self.volume.setValue(int(settings.get("preview_volume", 70)))
        self.vol_value = QLabel(f"{self.volume.value()}%")
        self.vol_value.setFixedWidth(44)
        self.vol_value.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.volume.valueChanged.connect(lambda v: self.vol_value.setText(f"{v}%"))
        vol_row.addWidget(self.volume)
        vol_row.addWidget(self.vol_value)
        layout.addWidget(
            _setting_row(
                tr(self._lang, "lbl_volume"),
                tr(self._lang, "desc_volume"),
                vol_row,
                "🎚",
            )
        )

        layout.addWidget(_divider())

        # --- AUDIO ANALYSIS ---
        layout.addWidget(_section_header(tr(self._lang, "sec_analysis")))

        self.preset = QComboBox()
        self.preset.addItem(tr(self._lang, "preset_low"), "Low")
        self.preset.addItem(tr(self._lang, "preset_medium"), "Medium")
        self.preset.addItem(tr(self._lang, "preset_high"), "High")
        self.preset.addItem(tr(self._lang, "preset_custom"), "Custom")
        style_combo_popup(self.preset)
        layout.addWidget(
            _setting_row(
                tr(self._lang, "lbl_preset"),
                tr(self._lang, "desc_preset"),
                self.preset,
                "⚡",
            )
        )

        self.strictness = QComboBox()
        self.strictness.addItem(tr(self._lang, "strictness_standard"), "Standard")
        self.strictness.addItem(
            tr(self._lang, "strictness_strict"), "Strict Audiophile"
        )
        self.strictness.addItem(tr(self._lang, "strictness_lenient"), "Lenient")
        saved_strictness = str(settings.get("strictness", "Standard"))
        strictness_index = self.strictness.findData(saved_strictness)
        self.strictness.setCurrentIndex(strictness_index if strictness_index >= 0 else 0)
        style_combo_popup(self.strictness)
        layout.addWidget(
            _setting_row(
                tr(self._lang, "lbl_strictness"),
                tr(self._lang, "desc_strictness"),
                self.strictness,
                "🛡",
            )
        )

        cutoff_row = QHBoxLayout()
        self.cutoff = QSlider(Qt.Orientation.Horizontal)
        self.cutoff.setRange(180, 235)
        self.cutoff.setValue(int(round(settings.get("min_cutoff_khz", 20.5) * 10)))
        self.cutoff_label = QLabel(f"{self.cutoff.value() / 10:.1f} kHz")
        self.cutoff_label.setFixedWidth(64)
        self.cutoff_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.cutoff.valueChanged.connect(
            lambda value: self.cutoff_label.setText(f"{value / 10:.1f} kHz")
        )
        cutoff_row.addWidget(self.cutoff)
        cutoff_row.addWidget(self.cutoff_label)
        layout.addWidget(
            _setting_row(
                tr(self._lang, "lbl_min_cutoff"),
                tr(self._lang, "desc_min_cutoff"),
                cutoff_row,
                "〜",
            )
        )

        self.detect_hires = QCheckBox(tr(self._lang, "lbl_detect_hires"))
        self.detect_hires.setChecked(bool(settings.get("detect_upsampled_hires", True)))
        layout.addWidget(
            _setting_row(
                tr(self._lang, "lbl_detect_hires"),
                tr(self._lang, "desc_detect_hires"),
                self.detect_hires,
                "◈",
            )
        )

        self.threads = QSpinBox()
        self.threads.setRange(1, 4)
        self.threads.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
        self.threads.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.threads.setFixedSize(56, 32)
        self.threads.setValue(
            int(settings.get("worker_threads", safe_default_worker_threads()))
        )
        btn_dec = QPushButton("−")
        btn_inc = QPushButton("+")
        btn_style = (
            "QPushButton { background-color: #232732; color: #F3F4F6; "
            "border: 1px solid #374151; border-radius: 6px; "
            "font-size: 16px; font-weight: 700; min-width: 0px; padding: 0px; }"
            "QPushButton:hover { border-color: #10B981; color: #10B981; }"
        )
        btn_dec.setFixedSize(32, 32)
        btn_inc.setFixedSize(32, 32)
        btn_dec.setStyleSheet(btn_style)
        btn_inc.setStyleSheet(btn_style)
        btn_dec.clicked.connect(lambda: self.threads.stepDown())
        btn_inc.clicked.connect(lambda: self.threads.stepUp())
        threads_row = QHBoxLayout()
        threads_row.setContentsMargins(0, 0, 0, 0)
        threads_row.setSpacing(6)
        threads_row.addStretch()
        threads_row.addWidget(btn_dec)
        threads_row.addWidget(self.threads)
        threads_row.addWidget(btn_inc)
        rec_threads = safe_default_worker_threads()
        threads_desc = (
            f"{tr(self._lang, 'desc_threads')} "
            f"{tr(self._lang, 'threads_hint', rec=rec_threads)}"
        )
        layout.addWidget(
            _setting_row(
                tr(self._lang, "lbl_threads"),
                threads_desc,
                threads_row,
                "⚙",
            )
        )

        q_row = QHBoxLayout()
        q_row.setSpacing(8)
        self.quarantine = QLineEdit(
            settings.get("quarantine_dir", str(Path.home() / "TrueAudio Quarantine"))
        )
        self.quarantine.setMinimumWidth(210)
        browse_q = QPushButton(tr(self._lang, "btn_browse"))
        browse_q.clicked.connect(self._browse_quarantine)
        q_row.addWidget(self.quarantine)
        q_row.addWidget(browse_q)
        layout.addWidget(
            _setting_row(
                tr(self._lang, "lbl_quarantine"),
                tr(self._lang, "desc_quarantine"),
                q_row,
                "📁",
            )
        )

        # Initialize preset dropdown & wire auto-Custom detection
        saved_preset = settings.get("detection_preset", self._detect_matching_preset())
        p_idx = self.preset.findData(saved_preset)
        self.preset.setCurrentIndex(p_idx if p_idx >= 0 else 3)
        self.preset.currentIndexChanged.connect(self._on_preset_selected)
        self.cutoff.valueChanged.connect(self._on_manual_analysis_change)
        self.detect_hires.toggled.connect(self._on_manual_analysis_change)
        self.threads.valueChanged.connect(self._on_manual_analysis_change)
        if self.preset.currentData() in DETECTION_PRESETS:
            self._on_preset_selected(self.preset.currentIndex())

        layout.addWidget(_divider())

        # --- SPECTROGRAM DISPLAY ---
        layout.addWidget(_section_header(tr(self._lang, "sec_display")))

        self.palette = QComboBox()
        self.palette.addItems(["inferno", "viridis", "emerald", "gray"])
        self.palette.setCurrentText(settings.get("palette", "inferno"))
        style_combo_popup(self.palette)
        layout.addWidget(
            _setting_row(
                tr(self._lang, "lbl_palette"),
                tr(self._lang, "desc_palette"),
                self.palette,
                "◐",
            )
        )

        self.fft_size = QComboBox()
        self.fft_size.addItems(["2048", "4096", "8192"])
        self.fft_size.setCurrentText(str(settings.get("fft_size", 4096)))
        style_combo_popup(self.fft_size)
        layout.addWidget(
            _setting_row(
                tr(self._lang, "lbl_fft"),
                tr(self._lang, "desc_fft"),
                self.fft_size,
                "▦",
            )
        )

        self.show_cutoff = QCheckBox(tr(self._lang, "lbl_show_cutoff"))
        self.show_cutoff.setChecked(bool(settings.get("show_cutoff_line", True)))
        layout.addWidget(
            _setting_row(
                tr(self._lang, "lbl_show_cutoff"),
                tr(self._lang, "desc_show_cutoff"),
                self.show_cutoff,
                "━",
            )
        )

        layout.addWidget(_divider())

        # --- EXPORT DEFAULTS ---
        layout.addWidget(_section_header(tr(self._lang, "sec_export")))

        self.export_format = QComboBox()
        self.export_format.addItems(["PDF", "CSV", "JSON", "HTML", "M3U"])
        self.export_format.setCurrentText(settings.get("export_format", "PDF"))
        style_combo_popup(self.export_format)
        layout.addWidget(
            _setting_row(
                tr(self._lang, "lbl_export_fmt"),
                tr(self._lang, "desc_export_fmt"),
                self.export_format,
                "▤",
            )
        )

        e_row = QHBoxLayout()
        e_row.setSpacing(8)
        self.export_dir = QLineEdit(settings.get("export_dir", str(Path.home())))
        self.export_dir.setMinimumWidth(210)
        browse_e = QPushButton(tr(self._lang, "btn_browse"))
        browse_e.clicked.connect(self._browse_export_dir)
        e_row.addWidget(self.export_dir)
        e_row.addWidget(browse_e)
        layout.addWidget(
            _setting_row(
                tr(self._lang, "lbl_export_dir"),
                tr(self._lang, "desc_export_dir"),
                e_row,
                "📂",
            )
        )

        layout.addStretch()
        scroll.setWidget(body)
        root.addWidget(scroll, 1)

        # Clean, unclipped footer row
        footer = QHBoxLayout()
        footer.setContentsMargins(0, 4, 4, 0)
        footer.setSpacing(10)

        self.reset_btn = QPushButton(tr(self._lang, "btn_reset_defaults"))
        self.reset_btn.setStyleSheet(
            "QPushButton { background-color: #1A1D24; color: #9CA3AF; "
            "border: 1px solid #2A2F3A; padding: 8px 16px; border-radius: 5px; }"
            "QPushButton:hover { border-color: #F59E0B; color: #F59E0B; }"
        )
        self.reset_btn.clicked.connect(self._reset_defaults)
        footer.addWidget(self.reset_btn)
        self.reset_notice = QLabel("")
        self.reset_notice.setStyleSheet(
            "QLabel { color: #10B981; font-size: 11px; border: none; background: transparent; }"
        )
        footer.addWidget(self.reset_notice)
        footer.addStretch()

        save_btn = QPushButton(tr(self._lang, "btn_save"))
        save_btn.setStyleSheet(
            "QPushButton { background-color: #10B981; color: #0B0F0D; font-weight: 700; "
            "border: none; padding: 8px 22px; border-radius: 5px; min-width: 96px; }"
            "QPushButton:hover { background-color: #34D399; }"
        )
        save_btn.clicked.connect(self.accept)

        cancel_btn = QPushButton(tr(self._lang, "btn_cancel"))
        cancel_btn.setStyleSheet(
            "QPushButton { background-color: #1A1D24; color: #F3F4F6; "
            "border: 1px solid #2A2F3A; padding: 8px 22px; border-radius: 5px; min-width: 96px; }"
            "QPushButton:hover { border-color: #9CA3AF; }"
        )
        cancel_btn.clicked.connect(self.reject)

        footer.addWidget(save_btn)
        footer.addWidget(cancel_btn)
        root.addLayout(footer)

    def _detect_matching_preset(self) -> str:
        cur = (
            round(self.cutoff.value() / 10.0, 1),
            self.detect_hires.isChecked(),
            self.threads.value(),
        )
        for key, vals in DETECTION_PRESETS.items():
            if cur == vals:
                return key
        return "Custom"

    def _on_preset_selected(self, _index: int):
        preset_key = self.preset.currentData()
        if preset_key not in DETECTION_PRESETS:
            return
        cutoff_khz, detect_hires, threads = DETECTION_PRESETS[preset_key]
        self._applying_preset = True
        try:
            self.cutoff.setValue(int(round(cutoff_khz * 10)))
            self.detect_hires.setChecked(detect_hires)
            self.threads.setValue(threads)
        finally:
            self._applying_preset = False

    def _on_manual_analysis_change(self, *_args):
        if self._applying_preset:
            return
        idx = self.preset.findData("Custom")
        if idx >= 0 and idx != self.preset.currentIndex():
            self.preset.blockSignals(True)
            self.preset.setCurrentIndex(idx)
            self.preset.blockSignals(False)

    def _on_language_preview_changed(self, language: str):
        if language not in SUPPORTED_LANGUAGES:
            return
        old_language = self._lang
        self._lang = language

        old_table = TRANSLATIONS.get(old_language, TRANSLATIONS["English"])
        new_table = TRANSLATIONS.get(language, TRANSLATIONS["English"])

        def remap(text: str) -> str:
            for key, old_text in old_table.items():
                if text == old_text:
                    return new_table.get(key, old_text)
            return text

        self.setWindowTitle(remap(self.windowTitle()))
        rec_threads = safe_default_worker_threads()
        old_threads_full = (
            f"{old_table.get('desc_threads', '')} "
            f"{old_table.get('threads_hint', '').format(rec=rec_threads)}"
        )
        new_threads_full = (
            f"{new_table.get('desc_threads', '')} "
            f"{new_table.get('threads_hint', '').format(rec=rec_threads)}"
        )
        for widget in self.findChildren(QWidget):
            if isinstance(widget, (QLabel, QPushButton, QCheckBox)):
                txt = widget.text()
                if txt == old_threads_full:
                    widget.setText(new_threads_full)
                else:
                    widget.setText(remap(txt))

        preset_names = {
            "Low": "preset_low",
            "Medium": "preset_medium",
            "High": "preset_high",
            "Custom": "preset_custom",
        }
        for index in range(self.preset.count()):
            data = self.preset.itemData(index)
            key = preset_names.get(str(data))
            if key:
                self.preset.setItemText(index, tr(language, key))

        strictness_names = {
            "Standard": "strictness_standard",
            "Strict Audiophile": "strictness_strict",
            "Lenient": "strictness_lenient",
        }
        for index in range(self.strictness.count()):
            data = self.strictness.itemData(index)
            key = strictness_names.get(str(data))
            if key:
                self.strictness.setItemText(index, tr(language, key))

    def _browse_quarantine(self):
        directory = QFileDialog.getExistingDirectory(
            self, tr(self._lang, "lbl_quarantine"), self.quarantine.text()
        )
        if directory:
            self.quarantine.setText(directory)

    def _browse_export_dir(self):
        directory = QFileDialog.getExistingDirectory(
            self, tr(self._lang, "lbl_export_dir"), self.export_dir.text()
        )
        if directory:
            self.export_dir.setText(directory)

    def _reset_defaults(self):
        self._applying_preset = True
        try:
            if self.output_device.count() > 0:
                self.output_device.setCurrentIndex(0)
            self.volume.setValue(70)
            m_idx = self.preset.findData("Medium")
            if m_idx >= 0:
                self.preset.setCurrentIndex(m_idx)
            s_idx = self.strictness.findData("Standard")
            if s_idx >= 0:
                self.strictness.setCurrentIndex(s_idx)
            self.cutoff.setValue(205)
            self.detect_hires.setChecked(True)
            self.threads.setValue(safe_default_worker_threads())
            self.quarantine.setText(str(Path.home() / "TrueAudio Quarantine"))
            self.palette.setCurrentText("inferno")
            self.fft_size.setCurrentText("4096")
            self.show_cutoff.setChecked(True)
            self.export_format.setCurrentText("PDF")
            self.export_dir.setText(str(Path.home()))
            self.reset_notice.setText(tr(self._lang, "msg_defaults_restored"))
        finally:
            self._applying_preset = False

    def values(self) -> dict:
        return {
            "language": self.language.currentText(),
            "audio_output": self.output_device.currentText(),
            "audio_output_device": self.output_device.currentData(),
            "preview_volume": self.volume.value(),
            "detection_preset": self.preset.currentData() or "Custom",
            "strictness": self.strictness.currentData(),
            "min_cutoff_khz": self.cutoff.value() / 10.0,
            "detect_upsampled_hires": self.detect_hires.isChecked(),
            "worker_threads": self.threads.value(),
            "quarantine_dir": self.quarantine.text(),
            "palette": self.palette.currentText(),
            "fft_size": int(self.fft_size.currentText()),
            "show_cutoff_line": self.show_cutoff.isChecked(),
            "export_format": self.export_format.currentText(),
            "export_dir": self.export_dir.text(),
        }


class ScanSummaryDialog(QDialog):
    """Pop-up summary displayed after a batch scan completes."""

    def __init__(
        self,
        total: int,
        genuine: int,
        fake: int,
        warning: int,
        corrupted: int,
        elapsed_sec: float,
        language: str = "English",
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle(tr(language, "dlg_summary_title"))
        self.setMinimumWidth(420)
        self.setStyleSheet("""
            QDialog { background-color: #121417; color: #F3F4F6; }
            QLabel { border: none; background: transparent; color: #F3F4F6; }
            """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(14)

        header = QLabel(tr(language, "sum_header"))
        header.setStyleSheet(
            "QLabel { font-size: 15px; font-weight: 700; color: #10B981; }"
        )
        layout.addWidget(header)

        def stat_box(label: str, value: str, color: str) -> QFrame:
            box = QFrame()
            box.setStyleSheet(
                "QFrame { background-color: #1A1D24; border: 1px solid #2A2F3A; border-radius: 6px; }"
            )
            col = QVBoxLayout(box)
            col.setContentsMargins(12, 10, 12, 10)
            col.setSpacing(2)
            t = QLabel(label)
            t.setStyleSheet("QLabel { color: #9CA3AF; font-size: 11px; border: none; }")
            v = QLabel(value)
            v.setStyleSheet(
                f"QLabel {{ color: {color}; font-size: 18px; font-weight: 700; border: none; }}"
            )
            col.addWidget(t)
            col.addWidget(v)
            return box

        row1 = QHBoxLayout()
        row1.setSpacing(10)
        row1.addWidget(stat_box(tr(language, "sum_total"), str(total), "#F3F4F6"))
        row1.addWidget(
            stat_box(tr(language, "sum_elapsed"), f"{elapsed_sec:.1f}s", "#38BDF8")
        )
        layout.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(8)
        row2.addWidget(
            stat_box(tr(language, "filter_genuine"), str(genuine), "#10B981")
        )
        row2.addWidget(stat_box(tr(language, "filter_fake"), str(fake), "#EF4444"))
        row2.addWidget(
            stat_box(tr(language, "filter_warning"), str(warning), "#F59E0B")
        )
        row2.addWidget(
            stat_box(tr(language, "filter_corrupted"), str(corrupted), "#A855F7")
        )
        layout.addLayout(row2)

        ok_row = QHBoxLayout()
        ok_row.addStretch()
        ok_btn = QPushButton(tr(language, "sum_ok"))
        ok_btn.setStyleSheet(
            "QPushButton { background-color: #10B981; color: #0B0F0D; font-weight: 700; "
            "border: none; padding: 8px 26px; border-radius: 5px; }"
            "QPushButton:hover { background-color: #34D399; }"
        )
        ok_btn.clicked.connect(self.accept)
        ok_row.addWidget(ok_btn)
        layout.addLayout(ok_row)


class ExportDialog(QDialog):
    def __init__(
        self,
        default_format: str = "PDF",
        default_dir: str = "",
        language: str = "English",
        has_selection: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        self.language = language
        self.setWindowTitle(tr(language, "dlg_export_title"))
        clamp_dialog_size(self, 520, 300, 420, 260)
        self.setStyleSheet("""
            QDialog { background-color: #121417; color: #F3F4F6; }
            QComboBox QAbstractItemView { background-color: #1F242D; color: #F3F4F6;
                border: 1px solid #10B981; selection-background-color: #10B981;
                selection-color: #121417; outline: 0; }
            QScrollArea { border: none; background: #121417; }
        """)
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(10)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(2, 2, 8, 2)
        layout.setSpacing(12)

        self.format_box = QComboBox()
        self.format_box.addItems(["PDF", "CSV", "JSON", "HTML", "M3U"])
        self.format_box.setCurrentText(default_format)
        style_combo_popup(self.format_box)

        self.scope_box = QComboBox()
        self.scope_box.addItem(tr(language, "export_scope_all"), "all")
        self.scope_box.addItem(tr(language, "export_scope_selected"), "selected")
        if has_selection:
            self.scope_box.setCurrentIndex(1)
        style_combo_popup(self.scope_box)

        self.path = QLineEdit(default_dir)
        browse = QPushButton(tr(language, "btn_browse"))
        browse.clicked.connect(self._browse)
        row = QHBoxLayout()
        row.addWidget(self.path)
        row.addWidget(browse)

        layout.addWidget(QLabel(tr(language, "lbl_format")))
        layout.addWidget(self.format_box)
        layout.addWidget(QLabel(tr(language, "lbl_scope")))
        layout.addWidget(self.scope_box)
        layout.addWidget(QLabel(tr(language, "lbl_output_dir")))
        layout.addLayout(row)

        scroll.setWidget(body)
        root.addWidget(scroll, 1)
        footer = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        footer.accepted.connect(self.accept)
        footer.rejected.connect(self.reject)
        root.addWidget(footer)

    def _browse(self):
        directory = QFileDialog.getExistingDirectory(
            self, tr(self.language, "lbl_output_dir"), self.path.text()
        )
        if directory:
            self.path.setText(directory)


class OrganizeByStatusDialog(QDialog):
    def __init__(
        self,
        files: Iterable[str],
        base_dir: str,
        status_by_path: Mapping[str, AnalysisStatus],
        language: str = "English",
        parent=None,
    ):
        super().__init__(parent)
        self.language = language
        self.setWindowTitle(tr(language, "dlg_organize_title"))
        clamp_dialog_size(self, 820, 480, 720, 420)
        self.files = [str(Path(path).resolve()) for path in files]
        self.status_by_path = status_by_path

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(4, 4, 8, 4)
        layout.setSpacing(10)

        intro = QLabel(tr(language, "org_intro"))
        intro.setStyleSheet(
            "QLabel { color: #9CA3AF; border: none; background: transparent; }"
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self.tag_fake = QCheckBox(tr(language, "org_tag_fake"))
        self.tag_fake.setChecked(True)
        self.tag_fake.toggled.connect(lambda _c: self._refresh_preview())

        self.remove_from_table = QCheckBox(tr(language, "org_remove_table"))
        self.remove_from_table.setChecked(True)

        self.base_dir_edit = QLineEdit(base_dir)
        self.base_dir_edit.textChanged.connect(lambda _t: self._refresh_preview())
        browse = QPushButton(tr(language, "btn_browse"))
        browse.clicked.connect(self._browse)
        folder_row = QHBoxLayout()
        folder_row.addWidget(QLabel(tr(language, "org_dest")))
        folder_row.addWidget(self.base_dir_edit, 1)
        folder_row.addWidget(browse)

        layout.addLayout(folder_row)
        layout.addWidget(self.tag_fake)
        layout.addWidget(self.remove_from_table)

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(
            [
                tr(language, "org_col_before"),
                tr(language, "org_col_status"),
                tr(language, "org_col_after"),
            ]
        )
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table, 1)

        scroll.setWidget(body)
        root.addWidget(scroll, 1)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self._refresh_preview()

    def _refresh_preview(self):
        self.table.setRowCount(0)
        root = Path(self.base_dir_edit.text()).expanduser()
        for src_text in self.files:
            src = Path(src_text)
            status = self.status_by_path.get(src_text, AnalysisStatus.PENDING)
            folder = STATUS_FOLDER_NAMES.get(status.value, "Pending")
            name = (
                f"[FAKE] {src.name}"
                if self.tag_fake.isChecked()
                and status == AnalysisStatus.FAKE
                and not src.stem.upper().startswith("[FAKE]")
                else src.name
            )
            row = self.table.rowCount()
            self.table.insertRow(row)
            self.table.setItem(row, 0, QTableWidgetItem(src.name))
            self.table.setItem(row, 1, QTableWidgetItem(status.value))
            self.table.setItem(row, 2, QTableWidgetItem(str(root / folder / name)))

    def _browse(self):
        directory = QFileDialog.getExistingDirectory(
            self, tr(self.language, "org_dest"), self.base_dir_edit.text()
        )
        if directory:
            self.base_dir_edit.setText(directory)


class PermanentDeleteDialog(QDialog):
    def __init__(self, files: Iterable[str], language: str = "English", parent=None):
        super().__init__(parent)
        self.file_list = list(files)
        self.setWindowTitle(tr(language, "dlg_delete_title"))
        self.resize(560, 340)
        self.setStyleSheet("QDialog { background-color: #121417; color: #F3F4F6; }")

        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        banner = QLabel(tr(language, "del_warning", count=len(self.file_list)))
        banner.setWordWrap(True)
        banner.setStyleSheet(
            "QLabel { background-color: #3B1219; color: #FCA5A5; border: 1px solid #EF4444; "
            "border-radius: 6px; padding: 10px 12px; font-weight: 600; }"
        )
        layout.addWidget(banner)

        listing = QListWidget()
        listing.setStyleSheet(
            "QListWidget { background-color: #1A1D24; border: 1px solid #2A2F3A; color: #F3F4F6; }"
        )
        for path in self.file_list:
            listing.addItem(path)
        layout.addWidget(listing, 1)

        row = QHBoxLayout()
        row.addStretch()
        cancel_btn = QPushButton(tr(language, "btn_cancel"))
        cancel_btn.clicked.connect(self.reject)
        delete_btn = QPushButton(tr(language, "del_confirm_btn"))
        delete_btn.setStyleSheet(
            "QPushButton { background-color: #DC2626; color: white; font-weight: 700; "
            "border: none; padding: 7px 16px; border-radius: 5px; }"
            "QPushButton:hover { background-color: #EF4444; }"
        )
        delete_btn.clicked.connect(self.accept)
        row.addWidget(cancel_btn)
        row.addWidget(delete_btn)
        layout.addLayout(row)


class ABComparisonDialog(QDialog):
    def __init__(
        self,
        left_path: str,
        right_path: str,
        language: str = "English",
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle(tr(language, "dlg_ab_title"))
        clamp_dialog_size(self, 1080, 700, 900, 600)
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(4, 4, 8, 4)
        row = QHBoxLayout()

        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.addWidget(QLabel(f"A — {Path(left_path).name}"))
        self.left_canvas = SpectrogramCanvas()
        left_layout.addWidget(self.left_canvas)

        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.addWidget(QLabel(f"B — {Path(right_path).name}"))
        self.right_canvas = SpectrogramCanvas()
        right_layout.addWidget(self.right_canvas)

        self.loading = QLabel(tr(language, "ab_rendering"))
        self.loading.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.loading)
        row.addWidget(left_widget)
        row.addWidget(right_widget)
        layout.addLayout(row)
        close_button = QPushButton(tr(language, "btn_close"))
        close_button.clicked.connect(self.accept)
        scroll.setWidget(body)
        root.addWidget(scroll, 1)
        footer = QHBoxLayout()
        footer.addStretch()
        footer.addWidget(close_button)
        root.addLayout(footer)

        QTimer.singleShot(30, lambda: self._render_async(left_path, right_path))

    def _render_async(self, left_path: str, right_path: str):
        self.left_canvas.render_track(left_path)
        self.right_canvas.render_track(right_path)
        QTimer.singleShot(250, self.loading.hide)


class CorruptedFilesDialog(QDialog):
    def __init__(self, results: Iterable, language: str = "English", parent=None):
        super().__init__(parent)
        self.language = language
        self.setWindowTitle(tr(language, "dlg_corrupted_title"))
        self.resize(720, 440)
        layout = QVBoxLayout(self)
        self.list = QListWidget()
        for result in results:
            item = QListWidgetItem(
                f"{result.file_name} — {result.error_code or 'ERR_DECODE_FAILURE'}"
            )
            item.setData(Qt.ItemDataRole.UserRole, result.error_log)
            self.list.addItem(item)
        self.list.itemClicked.connect(self._show_log)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setPlainText(tr(language, "corrupted_select_file"))
        self.log.setFont(QFont("Consolas", 9))
        layout.addWidget(self.list)
        layout.addWidget(self.log)
        close_button = QPushButton(tr(language, "btn_close"))
        close_button.clicked.connect(self.accept)
        layout.addWidget(close_button)

    def _show_log(self, item: QListWidgetItem):
        self.log.setPlainText(
            item.data(Qt.ItemDataRole.UserRole)
            or tr(self.language, "corrupted_no_data")
        )


class ShortcutsDialog(QDialog):
    def __init__(self, language: str = "English", parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr(language, "dlg_shortcuts_title"))
        self.resize(460, 380)
        layout = QVBoxLayout(self)
        shortcuts = [
            ("Space", tr(language, "ctx_play_pause")),
            ("Ctrl+A", tr(language, "shortcut_select_all")),
            ("Shift+Click", tr(language, "shortcut_select_range")),
            ("Ctrl+Click", tr(language, "shortcut_select_multiple")),
            ("Ctrl+W", tr(language, "ctx_open_folder")),
            ("F5", tr(language, "ctx_reanalyze")),
            ("Ctrl+M", tr(language, "ctx_full_spec")),
            ("Ctrl+G", tr(language, "ctx_save_spec")),
            ("Ctrl+E", tr(language, "ctx_export_selected")),
            ("Ctrl+O", tr(language, "ctx_mark_genuine")),
            ("Del", tr(language, "ctx_remove_list")),
            ("Shift+Del", tr(language, "ctx_delete_perm")),
            ("Ctrl+,", tr(language, "btn_settings")),
            ("Esc", tr(language, "btn_cancel_scan")),
        ]
        table = QTableWidget(len(shortcuts), 2)
        table.setHorizontalHeaderLabels(
            [
                tr(language, "shortcut_col_shortcut"),
                tr(language, "shortcut_col_action"),
            ]
        )
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for row, (shortcut, action) in enumerate(shortcuts):
            table.setItem(row, 0, QTableWidgetItem(shortcut))
            table.setItem(row, 1, QTableWidgetItem(action))
        table.resizeColumnToContents(0)
        layout.addWidget(table)
        close = QPushButton(tr(language, "btn_close"))
        close.clicked.connect(self.accept)
        layout.addWidget(close)
