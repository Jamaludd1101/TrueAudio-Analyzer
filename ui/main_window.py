from __future__ import annotations

import os
import re
import platform
import subprocess
import tempfile
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import soundfile as sf
from core.analyzer import (
    SUPPORTED_EXTENSIONS,
    AnalysisConfig,
    AnalysisStatus,
    AudioAnalysisResult,
)
from core.spectrogram import SpectrogramCanvas, _compute_downsampled_spectrogram
from core.worker import BatchScanManager
from PyQt6.QtCore import (
    QItemSelectionModel,
    QObject,
    QRunnable,
    QSettings,
    Qt,
    QThreadPool,
    QTimer,
    QUrl,
    pyqtSignal,
)
from PyQt6.QtGui import QColor, QFont, QGuiApplication, QIcon, QKeySequence, QShortcut
from PyQt6.QtMultimedia import QAudioOutput, QMediaPlayer
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QGridLayout,
    QScrollArea,
    QSlider,
    QSplitter,
    QStackedWidget,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from utils.file_ops import (
    delete_permanently,
    export_report,
    move_to_recycle_bin,
    organize_by_status,
)
from utils.i18n import tr
from utils.paths import get_resource_path

from ui.modals import (
    ABComparisonDialog,
    CorruptedFilesDialog,
    ExportDialog,
    OrganizeByStatusDialog,
    PermanentDeleteDialog,
    ScanSummaryDialog,
    SettingsDialog,
    ShortcutsDialog,
    safe_default_worker_threads,
    chevron_icon_url,
    style_combo_popup,
)

STATUS_STYLE_MAP: dict[str, tuple[QColor, QColor]] = {
    "GENUINE": (QColor("#10B981"), QColor(16, 185, 129, 34)),
    "FAKE": (QColor("#EF4444"), QColor(239, 68, 68, 42)),
    "WARNING": (QColor("#F59E0B"), QColor(245, 158, 11, 38)),
    "CORRUPTED": (QColor("#A855F7"), QColor(168, 85, 247, 38)),
    "PENDING": (QColor("#9CA3AF"), QColor(156, 163, 175, 20)),
    "SCANNING": (QColor("#3B82F6"), QColor(59, 130, 246, 30)),
}

MONO_FONT = QFont("Consolas", 9)
BOLD_FONT = QFont("Segoe UI", 9, QFont.Weight.Bold)
BOLD_MONO_FONT = QFont("Consolas", 9, QFont.Weight.Bold)


class EmptyState(QWidget):
    def __init__(self, add_files_cb, add_folder_cb, sample_cb, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(40, 40, 40, 40)
        layout.addStretch()

        icon = QLabel("AUDIO")
        icon.setObjectName("dropIcon")
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(icon)

        self.title_lbl = QLabel()
        self.title_lbl.setObjectName("emptyTitle")
        self.title_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.title_lbl)

        self.subtitle_lbl = QLabel()
        self.subtitle_lbl.setObjectName("emptySubtitle")
        self.subtitle_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.subtitle_lbl)

        buttons = QHBoxLayout()
        buttons.addStretch()
        self.btn_files = QPushButton()
        self.btn_files.clicked.connect(add_files_cb)
        self.btn_folder = QPushButton()
        self.btn_folder.clicked.connect(add_folder_cb)
        self.btn_sample = QPushButton()
        self.btn_sample.clicked.connect(sample_cb)
        buttons.addWidget(self.btn_files)
        buttons.addWidget(self.btn_folder)
        buttons.addWidget(self.btn_sample)
        buttons.addStretch()
        layout.addLayout(buttons)
        layout.addStretch()

    def apply_language(self, lang: str):
        self.title_lbl.setText(tr(lang, "empty_title"))
        self.subtitle_lbl.setText(tr(lang, "empty_subtitle"))
        self.btn_files.setText(tr(lang, "btn_add_files"))
        self.btn_folder.setText(tr(lang, "btn_add_folder"))
        self.btn_sample.setText(tr(lang, "empty_sample"))




class _SpecTaskSignals(QObject):
    finished = pyqtSignal(int, str, int, object, str)


class _SpectrogramTask(QRunnable):
    """Compute downsampled spectrogram off the GUI thread to avoid click freezes."""

    def __init__(self, request_id: int, file_path: str, fft_size: int):
        super().__init__()
        self.request_id = request_id
        self.file_path = file_path
        self.fft_size = int(fft_size)
        self.signals = _SpecTaskSignals()

    def run(self):
        try:
            data = _compute_downsampled_spectrogram(self.file_path, fft_size=self.fft_size)
            self.signals.finished.emit(self.request_id, self.file_path, self.fft_size, data, "")
        except Exception as exc:
            self.signals.finished.emit(self.request_id, self.file_path, self.fft_size, None, str(exc))


class TrackInspector(QWidget):
    def __init__(self, settings: dict, open_folder_cb, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.language = settings.get("language", "English")
        self._open_folder_cb = open_folder_cb
        self._current_result: AudioAnalysisResult | None = None
        self._batch_count: int | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(12)

        # 1. Verdict & explanation banner
        self.verdict_card = QFrame()
        self.verdict_card.setObjectName("inspectorCard")
        verdict_layout = QVBoxLayout(self.verdict_card)
        verdict_layout.setContentsMargins(10, 9, 10, 9)
        verdict_layout.setSpacing(5)
        self.verdict_banner = QLabel()
        self.verdict_banner.setWordWrap(True)
        self.verdict_banner.setObjectName("verdictBanner")
        self.verdict_explanation = QLabel()
        self.verdict_explanation.setWordWrap(True)
        self.verdict_explanation.setObjectName("verdictExplanation")
        verdict_layout.addWidget(self.verdict_banner)
        verdict_layout.addWidget(self.verdict_explanation)
        layout.addWidget(self.verdict_card)

        # 2. Technical metrics grid
        metrics_card = QFrame()
        metrics_card.setObjectName("inspectorCard")
        metrics_layout = QVBoxLayout(metrics_card)
        metrics_layout.setContentsMargins(8, 8, 8, 8)
        metrics_layout.setSpacing(6)
        metrics = QGridLayout()
        metrics.setHorizontalSpacing(8)
        metrics.setVerticalSpacing(8)
        self.card1, self.card1_title, self.card1_value = self._metric_card(
            "Dynamic Range", "—"
        )
        self.card2, self.card2_title, self.card2_value = self._metric_card(
            "True Peak", "—"
        )
        self.card3, self.card3_title, self.card3_value = self._metric_card(
            "Freq. Cutoff", "—"
        )
        self.card4, self.card4_title, self.card4_value = self._metric_card(
            "Bits/Sample", "—"
        )
        metrics.addWidget(self.card1, 0, 0)
        metrics.addWidget(self.card2, 0, 1)
        metrics.addWidget(self.card3, 1, 0)
        metrics.addWidget(self.card4, 1, 1)
        metrics_layout.addLayout(metrics)
        layout.addWidget(metrics_card)

        # 3. Source location and player
        source_card = QFrame()
        source_card.setObjectName("inspectorCard")
        source_layout = QVBoxLayout(source_card)
        source_layout.setContentsMargins(10, 8, 10, 8)
        source_layout.setSpacing(7)
        self.fp_title = QLabel()
        self.fp_title.setStyleSheet("QLabel { color: #9CA3AF; font-size: 11px; border: none; }")
        fp_row = QHBoxLayout()
        fp_row.setSpacing(6)
        self.filepath_edit = QLineEdit()
        self.filepath_edit.setReadOnly(True)
        self.filepath_edit.setFont(MONO_FONT)
        self.filepath_edit.setPlaceholderText("—")
        self.filepath_edit.setMinimumWidth(120)
        self.btn_open_folder = QPushButton(tr(self.language, "inspector_open_folder"))
        self.btn_open_folder.clicked.connect(self._on_open_folder)
        self.btn_copy_path = QPushButton(tr(self.language, "inspector_copy_path"))
        self.btn_copy_path.setFixedWidth(54)
        self.btn_copy_path.clicked.connect(self._copy_path)
        fp_row.addWidget(self.filepath_edit, 1)
        fp_row.addWidget(self.btn_open_folder)
        fp_row.addWidget(self.btn_copy_path)
        source_layout.addWidget(self.fp_title)
        source_layout.addLayout(fp_row)

        self.meta_label = QLabel("")
        self.meta_label.setWordWrap(True)
        self.meta_label.setObjectName("metaLabel")
        source_layout.addWidget(self.meta_label)

        player_row = QHBoxLayout()
        self.play_button = QPushButton()
        self.play_button.setFixedWidth(74)
        self.play_button.clicked.connect(self.toggle_play)
        self.seek = QSlider(Qt.Orientation.Horizontal)
        self.seek.setRange(0, 1000)
        self.seek.sliderMoved.connect(self._seek_to)
        self.vol_label = QLabel()
        self.volume = QSlider(Qt.Orientation.Horizontal)
        self.volume.setRange(0, 100)
        self.volume.setFixedWidth(72)
        self.volume.setValue(int(settings.get("preview_volume", 70)))
        player_row.addWidget(self.play_button)
        player_row.addWidget(self.seek, 1)
        player_row.addWidget(self.vol_label)
        player_row.addWidget(self.volume)
        source_layout.addLayout(player_row)

        quick_row = QHBoxLayout()
        quick_row.setSpacing(6)
        self.btn_jump_30s = QPushButton(tr(self.language, "btn_jump_30s"))
        self.btn_jump_30s.setToolTip(tr(self.language, "tip_jump_30s"))
        self.btn_jump_30s.setEnabled(False)
        self.btn_jump_peak = QPushButton(tr(self.language, "btn_jump_peak"))
        self.btn_jump_peak.setToolTip(tr(self.language, "tip_jump_peak"))
        self.btn_jump_peak.setEnabled(False)
        quick_row.addWidget(self.btn_jump_30s)
        quick_row.addWidget(self.btn_jump_peak)
        quick_row.addStretch()
        source_layout.addLayout(quick_row)

        layout.addWidget(source_card)
        layout.addStretch()
        scroll.setWidget(body)
        root.addWidget(scroll)

        self.player = QMediaPlayer(self)
        self.audio_output = QAudioOutput(self)
        self.player.setAudioOutput(self.audio_output)
        self._connect_volume_signal()
        self.audio_output.setVolume(self.volume.value() / 100.0)

        self.player.positionChanged.connect(self._update_position)
        self.player.playbackStateChanged.connect(self._update_play_state)

        self.apply_language(self.language)
        self.show_empty()

    def _on_open_folder(self):
        if self._current_result and self._open_folder_cb:
            self._open_folder_cb(self._current_result.file_path)

    def _copy_path(self):
        if self.filepath_edit.text():
            QGuiApplication.clipboard().setText(self.filepath_edit.text())

    def _connect_volume_signal(self):
        try:
            self.volume.valueChanged.disconnect()
        except TypeError:
            pass
        self.volume.valueChanged.connect(
            lambda v: self.audio_output.setVolume(v / 100.0)
        )

    def stop_and_clear(self):
        """Stop playback and release the OS file handle before moving/deleting."""
        if self.player.playbackState() != QMediaPlayer.PlaybackState.StoppedState:
            self.player.stop()
        self.player.setSource(QUrl())
        self.seek.blockSignals(True)
        self.seek.setValue(0)
        self.seek.blockSignals(False)

    def release_if_loaded(self, paths: Iterable[str]):
        if self._current_result and self._current_result.file_path in set(paths):
            self.stop_and_clear()

    def apply_output_device(self, device):
        if device is not None:
            new_out = QAudioOutput(device, self)
            new_out.setVolume(self.volume.value() / 100.0)
            self.audio_output = new_out
            self.player.setAudioOutput(new_out)
            self._connect_volume_signal()

    def _metric_card(self, label: str, value: str):
        frame = QFrame()
        frame.setObjectName("metricCard")
        col = QVBoxLayout(frame)
        col.setContentsMargins(10, 7, 10, 7)
        col.setSpacing(2)
        title = QLabel(label)
        title.setObjectName("metricTitle")
        val = QLabel(value)
        val.setObjectName("metricValue")
        col.addWidget(title)
        col.addWidget(val)
        return frame, title, val

    def _set_single_headers(self):
        self.card1_title.setText(tr(self.language, "inspector_dr"))
        self.card2_title.setText(tr(self.language, "inspector_peak"))
        self.card3_title.setText(tr(self.language, "inspector_cutoff"))
        self.card4_title.setText(tr(self.language, "inspector_bits"))

    def _set_batch_headers(self):
        self.card1_title.setText(tr(self.language, "inspector_batch_genuine"))
        self.card2_title.setText(tr(self.language, "inspector_batch_fake"))
        self.card3_title.setText(tr(self.language, "inspector_batch_warning"))
        self.card4_title.setText(tr(self.language, "inspector_corrupted"))

    def apply_language(self, lang: str):
        self.language = lang
        self.fp_title.setText(tr(lang, "inspector_filepath"))
        self.btn_open_folder.setText(tr(lang, "inspector_open_folder"))
        self.btn_copy_path.setText(tr(lang, "inspector_copy_path"))
        self.vol_label.setText(tr(lang, "inspector_volume"))
        self.btn_jump_30s.setText(tr(lang, "btn_jump_30s"))
        self.btn_jump_30s.setToolTip(tr(lang, "tip_jump_30s"))
        self.btn_jump_peak.setText(tr(lang, "btn_jump_peak"))
        self.btn_jump_peak.setToolTip(tr(lang, "tip_jump_peak"))
        self.card1.setToolTip(tr(lang, "tooltip_dynamic_range"))
        self.card2.setToolTip(tr(lang, "tooltip_true_peak"))
        self.card3.setToolTip(tr(lang, "tooltip_freq_cutoff"))
        self.card4.setToolTip(tr(lang, "tooltip_bits"))
        self._update_play_state(self.player.playbackState())

        if self._batch_count is not None:
            self._set_batch_headers()
            self.verdict_banner.setText(
                f"{tr(lang, 'inspector_batch_title')} — "
                f"{tr(lang, 'inspector_batch_count', count=self._batch_count)}"
            )
        else:
            self._set_single_headers()
            if self._current_result is None:
                self.verdict_banner.setText(tr(lang, "inspector_empty"))
            else:
                self.verdict_explanation.setText(
                    self._format_verdict_explanation(self._current_result)
                )

    def show_empty(self):
        self._current_result = None
        self._batch_count = None
        self._set_single_headers()
        self.stop_and_clear()
        self.verdict_banner.setText(tr(self.language, "inspector_empty"))
        self.verdict_banner.setStyleSheet(
            "QLabel { background-color: #1A1D24; color: #9CA3AF; border: 1px solid #2A2F3A; "
            "border-radius: 6px; padding: 10px 12px; font-weight: 500; }"
        )
        self.card1_value.setText("—")
        self.card2_value.setText("—")
        self.card3_value.setText("—")
        self.card4_value.setText("—")
        self.card1_value.setStyleSheet("")
        self.card2_value.setStyleSheet("")
        self.card3_value.setStyleSheet("")
        self.card4_value.setStyleSheet("")
        self.verdict_explanation.setText("")
        self.meta_label.setText("")
        self.filepath_edit.clear()
        self.btn_open_folder.setEnabled(False)
        self.btn_copy_path.setEnabled(False)
        self.btn_jump_30s.setEnabled(False)
        self.btn_jump_peak.setEnabled(False)

    def _format_verdict_explanation(self, result: AudioAnalysisResult) -> str:
        if getattr(result, "marked_genuine", False):
            return tr(self.language, "verdict_marked_genuine")
        if result.status == AnalysisStatus.GENUINE:
            return tr(
                self.language,
                "verdict_genuine",
                cutoff=result.freq_cutoff_khz,
                bits=result.bit_depth,
            )
        if result.status == AnalysisStatus.FAKE:
            return tr(
                self.language,
                "verdict_fake",
                cutoff=result.freq_cutoff_khz,
                bitrate=result.detected_bitrate_kbps,
            )
        if result.status == AnalysisStatus.WARNING:
            return tr(
                self.language,
                "verdict_warning",
                cutoff=result.freq_cutoff_khz,
            )
        return tr(self.language, "verdict_corrupted")

    def show_track(self, result: AudioAnalysisResult, defer_audio: bool = False):
        self._current_result = result
        self._batch_count = None
        self._set_single_headers()

        color_hex = {
            AnalysisStatus.GENUINE: "#10B981",
            AnalysisStatus.FAKE: "#EF4444",
            AnalysisStatus.WARNING: "#F59E0B",
            AnalysisStatus.CORRUPTED: "#A855F7",
        }.get(result.status, "#6B7280")
        text_color = (
            "#0B0F0D"
            if result.status in (AnalysisStatus.GENUINE, AnalysisStatus.WARNING)
            else "#FFFFFF"
        )

        self.verdict_banner.setText(result.status.value)
        self.verdict_explanation.setText(self._format_verdict_explanation(result))
        self.verdict_banner.setStyleSheet(
            f"QLabel {{ background: transparent; color: {color_hex}; border: none; "
            "font-size: 14px; padding: 0px; font-weight: 800; }"
        )
        self.card1_value.setText(result.dynamic_range_dr or "—")
        self.card2_value.setText(result.true_peak_dbfs or "—")
        self.card3_value.setText(
            f"{result.freq_cutoff_khz:.1f} kHz" if result.freq_cutoff_khz else "—"
        )
        self.card4_value.setText(
            f"{result.bit_depth}-bit" if result.bit_depth else "—"
        )
        self.card1_value.setStyleSheet("")
        self.card2_value.setStyleSheet("")
        self.card3_value.setStyleSheet("")

        bd = f"{result.bit_depth}-bit" if result.bit_depth else "—"
        self.meta_label.setText(
            f"{result.fmt}  •  {result.sample_rate_hz:,} Hz  •  {bd}  •  "
            f"{result.channels} ch  •  {result.duration_sec:.1f} sec"
        )
        self.filepath_edit.setText(result.file_path)
        self.filepath_edit.setToolTip(result.file_path)
        self.filepath_edit.setCursorPosition(0)
        self.btn_open_folder.setEnabled(Path(result.file_path).exists())
        self.btn_copy_path.setEnabled(bool(result.file_path))
        has_file = Path(result.file_path).exists()
        self.btn_jump_30s.setEnabled(has_file)
        self.btn_jump_peak.setEnabled(has_file)

        if not defer_audio:
            self.load_audio_source(result.file_path)

    def load_audio_source(self, file_path: str):
        if file_path and Path(file_path).exists():
            target = QUrl.fromLocalFile(file_path)
            if self.player.source() != target:
                self.player.setSource(target)

    def jump_and_play(self, target_sec: float):
        if not self._current_result or not Path(self._current_result.file_path).exists():
            return
        if self.player.source().isEmpty():
            self.load_audio_source(self._current_result.file_path)
        pos_ms = max(0, int(target_sec * 1000))
        duration_ms = self.player.duration()
        if duration_ms > 0 and pos_ms >= duration_ms:
            pos_ms = duration_ms // 3
        self.player.setPosition(pos_ms)
        self.player.play()

    def show_batch(self, results: list[AudioAnalysisResult]):
        self._current_result = None
        self._batch_count = len(results)
        self._set_batch_headers()

        genuines = sum(1 for r in results if r.status == AnalysisStatus.GENUINE)
        fakes = sum(1 for r in results if r.status == AnalysisStatus.FAKE)
        warnings = sum(1 for r in results if r.status == AnalysisStatus.WARNING)

        self.verdict_banner.setText(
            f"{tr(self.language, 'inspector_batch_title')} — "
            f"{tr(self.language, 'inspector_batch_count', count=len(results))}"
        )
        self.verdict_banner.setStyleSheet(
            "QLabel { background-color: #1E293B; color: #F3F4F6; border: 1px solid #334155; "
            "border-radius: 6px; padding: 9px 12px; font-weight: 700; }"
        )
        self.card1_value.setText(str(genuines))
        self.card1_value.setStyleSheet("QLabel { color: #10B981; border: none; }")
        self.card2_value.setText(str(fakes))
        self.card2_value.setStyleSheet("QLabel { color: #EF4444; border: none; }")
        self.card3_value.setText(str(warnings))
        self.card3_value.setStyleSheet("QLabel { color: #F59E0B; border: none; }")
        corrupted = sum(1 for r in results if r.status == AnalysisStatus.CORRUPTED)
        self.card4_value.setText(str(corrupted))
        self.card4_value.setStyleSheet("QLabel { color: #A855F7; border: none; }")
        self.verdict_explanation.setText(
            tr(self.language, "verdict_batch_explanation")
        )
        self.meta_label.setText("")
        self.filepath_edit.clear()
        self.btn_open_folder.setEnabled(False)
        self.btn_copy_path.setEnabled(False)

    def toggle_play(self):
        if self._current_result and self.player.source().isEmpty():
            self.load_audio_source(self._current_result.file_path)
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
        else:
            self.player.play()

    def _seek_to(self, position: int):
        duration = self.player.duration()
        if duration > 0:
            self.player.setPosition(int(duration * position / 1000))

    def _update_position(self, position: int):
        duration = self.player.duration()
        if duration > 0:
            self.seek.blockSignals(True)
            self.seek.setValue(int(position * 1000 / duration))
            self.seek.blockSignals(False)

    def _update_play_state(self, state):
        key = (
            "inspector_pause"
            if state == QMediaPlayer.PlaybackState.PlayingState
            else "inspector_play"
        )
        self.play_button.setText(tr(self.language, key))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("TrueAudio Analyzer")
        _icon_path = get_resource_path("assets/icon.ico")
        if not os.path.exists(_icon_path):
            _icon_path = get_resource_path("assets/icon.png")
        if os.path.exists(_icon_path):
            self.setWindowIcon(QIcon(_icon_path))
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            available = screen.availableGeometry()
            width = min(1380, max(1280, int(available.width() * 0.92)))
            height = min(860, max(760, int(available.height() * 0.92)))
        else:
            width, height = 1380, 860
        self.setMinimumSize(1280, 760)
        self.resize(width, height)
        self.setAcceptDrops(True)

        self._qsettings = QSettings("TrueAudio", "TrueAudioAnalyzer")
        self.results: dict[str, AudioAnalysisResult] = {}
        self.selected_path: str | None = None
        self._spec_request_id = 0
        self._pending_track: AudioAnalysisResult | None = None
        self._selection_timer = QTimer(self)
        self._selection_timer.setSingleShot(True)
        self._selection_timer.setInterval(100)
        self._selection_timer.timeout.connect(self._flush_deferred_selection)
        self.active_filter = "All"
        self._temp_files: list[str] = []
        self._scan_started_at: float = 0.0
        self._scan_batch_paths: list[str] = []
        self._queued_auto_paths: list[str] = []

        self.settings = {
            "language": self._qsettings.value("language", "English"),
            "preview_volume": int(self._qsettings.value("preview_volume", 70)),
            "detection_preset": self._qsettings.value("detection_preset", "Medium"),
            "strictness": self._qsettings.value("strictness", "Standard"),
            "min_cutoff_khz": float(self._qsettings.value("min_cutoff_khz", 20.5)),
            "detect_upsampled_hires": self._qsettings.value(
                "detect_upsampled_hires", True, type=bool
            ),
            "worker_threads": int(
                self._qsettings.value("worker_threads", safe_default_worker_threads())
            ),
            "quarantine_dir": self._qsettings.value(
                "quarantine_dir", str(Path.home() / "TrueAudio Quarantine")
            ),
            "palette": self._qsettings.value("palette", "inferno"),
            "fft_size": int(self._qsettings.value("fft_size", 4096)),
            "show_cutoff_line": self._qsettings.value(
                "show_cutoff_line", True, type=bool
            ),
            "export_format": self._qsettings.value("export_format", "PDF"),
            "export_dir": self._qsettings.value("export_dir", str(Path.home())),
        }

        self._row_by_path: dict[str, int] = {}
        self._pending_ui_updates: dict[str, AudioAnalysisResult] = {}
        self._pending_progress: tuple[int, int, str] | None = None

        self._flush_timer = QTimer(self)
        self._flush_timer.setInterval(150)
        self._flush_timer.timeout.connect(self._flush_pending_updates)

        self.scan_manager = BatchScanManager(self.settings["worker_threads"])
        self.scan_manager.result_ready.connect(self._analysis_result)
        self.scan_manager.progress.connect(self._scan_progress)
        self.scan_manager.batch_finished.connect(self._scan_finished)

        self._build_menu()
        self._build_toolbar()
        self._build_workspace()

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_label = QLabel()
        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedWidth(220)
        self.progress_bar.hide()
        self.status_bar.addWidget(self.status_label, 1)
        self.status_bar.addPermanentWidget(self.progress_bar)

        self._setup_shortcuts()
        self._apply_styles()
        self.apply_language()
        self._show_empty_state()

    @property
    def lang(self) -> str:
        return self.settings.get("language", "English")

    def _build_menu(self):
        self.file_menu = self.menuBar().addMenu("")
        self.act_add_files = self.file_menu.addAction("")
        self.act_add_files.triggered.connect(self.add_files)
        self.act_add_folder = self.file_menu.addAction("")
        self.act_add_folder.triggered.connect(self.add_folder)
        self.act_settings = self.file_menu.addAction("")
        self.act_settings.triggered.connect(self.open_settings)
        self.file_menu.addSeparator()
        self.act_exit = self.file_menu.addAction("")
        self.act_exit.triggered.connect(self.close)

        self.help_menu = self.menuBar().addMenu("")
        self.act_corrupted_log = self.help_menu.addAction("")
        self.act_corrupted_log.triggered.connect(self.open_corrupted_log)
        self.act_shortcuts = self.help_menu.addAction("")
        self.act_shortcuts.triggered.connect(self.open_shortcuts)

    def _build_toolbar(self):
        bar = QFrame()
        bar.setObjectName("toolbar")
        row = QHBoxLayout(bar)
        row.setContentsMargins(10, 8, 10, 8)
        row.setSpacing(8)
        bar.setMinimumWidth(0)

        self.btn_add_files = QPushButton()
        self.btn_add_files.clicked.connect(self.add_files)
        self.btn_add_folder = QPushButton()
        self.btn_add_folder.clicked.connect(self.add_folder)
        self.btn_rescan = QPushButton()
        self.btn_rescan.setObjectName("primaryBtn")
        self.btn_rescan.clicked.connect(lambda: self.start_scan())
        self.btn_cancel = QPushButton()
        self.btn_cancel.clicked.connect(self.cancel_scan)
        self.btn_cancel.hide()
        self.btn_clear = QPushButton()
        self.btn_clear.clicked.connect(self.clear_list)
        self.btn_export = QPushButton()
        self.btn_export.clicked.connect(self.open_export_dialog)
        self.btn_organize = QPushButton()
        self.btn_organize.clicked.connect(self.organize_selected)
        self.btn_settings = QPushButton()
        self.btn_settings.clicked.connect(self.open_settings)

        for btn in (
            self.btn_add_files,
            self.btn_add_folder,
            self.btn_rescan,
            self.btn_cancel,
            self.btn_clear,
            self.btn_export,
            self.btn_organize,
            self.btn_settings,
        ):
            row.addWidget(btn)
        row.addStretch()
        self.toolbar_widget = bar

    def _build_workspace(self):
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 6, 8, 6)
        root.setSpacing(6)
        root.addWidget(self.toolbar_widget)

        self.stack = QStackedWidget()
        self.empty_state = EmptyState(
            self.add_files, self.add_folder, self.load_sample_test
        )
        self.stack.addWidget(self.empty_state)

        workspace = QWidget()
        ws_layout = QVBoxLayout(workspace)
        ws_layout.setContentsMargins(0, 0, 0, 0)
        ws_layout.setSpacing(6)

        # Search + quick filter pills
        filter_row = QHBoxLayout()
        filter_row.setSpacing(6)
        self.search = QLineEdit()
        self.search.textChanged.connect(self.apply_filters)
        filter_row.addWidget(self.search, 1)

        self.btn_regex = QPushButton(".*")
        self.btn_regex.setCheckable(True)
        self.btn_regex.setFixedWidth(36)
        self.btn_regex.setObjectName("filterPill")
        self.btn_regex.setToolTip(tr(self.lang, "tip_regex"))
        self.btn_regex.toggled.connect(self.apply_filters)
        filter_row.addWidget(self.btn_regex)

        self.cutoff_filter = QComboBox()
        self.cutoff_filter.addItem(tr(self.lang, "cutoff_all"), "all")
        self.cutoff_filter.addItem(tr(self.lang, "cutoff_lt16"), "lt16")
        self.cutoff_filter.addItem(tr(self.lang, "cutoff_16_20"), "16_20")
        self.cutoff_filter.addItem(tr(self.lang, "cutoff_20_22"), "20_22")
        self.cutoff_filter.addItem(tr(self.lang, "cutoff_gt22"), "gt22")
        self.cutoff_filter.setToolTip(tr(self.lang, "tip_cutoff_filter"))
        style_combo_popup(self.cutoff_filter, min_width=132, max_width=168)
        self.cutoff_filter.currentIndexChanged.connect(self.apply_filters)
        filter_row.addWidget(self.cutoff_filter)

        self.filter_buttons: dict[str, QPushButton] = {}
        for name in ("All", "Genuine", "Fake", "Warning", "Corrupted"):
            btn = QPushButton(name)
            btn.setCheckable(True)
            btn.setChecked(name == "All")
            btn.setObjectName("filterPill")
            btn.clicked.connect(lambda _c, n=name: self._set_filter(n))
            self.filter_buttons[name] = btn
            filter_row.addWidget(btn)
        ws_layout.addLayout(filter_row)

        splitter = QSplitter(Qt.Orientation.Vertical)
        self._main_splitter = splitter

        # 9 columns (no checkboxes): Status | File Name | Format | Bits/Sample | Claimed | Detected | Cutoff | SR | Size
        self.table = QTableWidget(0, 9)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self.show_context_menu)
        self.table.selectionModel().selectionChanged.connect(self._on_selection_changed)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(28)
        self.table.setSortingEnabled(True)

        header = self.table.horizontalHeader()
        header.setMinimumSectionSize(56)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for col in range(2, 9):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        splitter.addWidget(self.table)

        # Bottom split: Spectrogram (left) + Track Inspector (right)
        bottom = QSplitter(Qt.Orientation.Horizontal)
        self._bottom_splitter = bottom

        spec_container = QWidget()
        spec_layout = QVBoxLayout(spec_container)
        spec_layout.setContentsMargins(0, 0, 0, 0)
        spec_layout.setSpacing(4)

        self.spectrogram = SpectrogramCanvas()
        self.spectrogram.hovered.connect(self._on_spec_hover)
        spec_layout.addWidget(self.spectrogram, 1)

        self.hover_label = QLabel("")
        self.hover_label.setObjectName("hoverLabel")
        spec_layout.addWidget(self.hover_label)

        spec_controls = QHBoxLayout()
        spec_controls.setSpacing(6)
        self.lbl_palette = QLabel()
        self.palette_box = QComboBox()
        self.palette_box.addItems(["inferno", "viridis", "emerald", "gray"])
        self.palette_box.setCurrentText(self.settings["palette"])
        self.palette_box.currentTextChanged.connect(self._on_spec_option_changed)
        style_combo_popup(self.palette_box, min_width=116, max_width=148)

        self.lbl_fft = QLabel()
        self.fft_box = QComboBox()
        self.fft_box.addItems(["2048", "4096", "8192"])
        self.fft_box.setCurrentText(str(self.settings["fft_size"]))
        self.fft_box.currentTextChanged.connect(self._on_spec_option_changed)
        style_combo_popup(self.fft_box, min_width=88, max_width=112)

        self.cutoff_chk = QCheckBox()
        self.cutoff_chk.setChecked(self.settings["show_cutoff_line"])
        self.cutoff_chk.toggled.connect(self._on_spec_option_changed)

        self.btn_expand = QPushButton()
        self.btn_expand.clicked.connect(
            lambda: self.view_full_spectrogram(self._primary_target_path())
        )

        spec_controls.addWidget(self.lbl_palette)
        spec_controls.addWidget(self.palette_box)
        spec_controls.addWidget(self.lbl_fft)
        spec_controls.addWidget(self.fft_box)
        spec_controls.addWidget(self.cutoff_chk)
        spec_controls.addStretch()
        spec_controls.addWidget(self.btn_expand)
        spec_layout.addLayout(spec_controls)

        self.inspector = TrackInspector(
            self.settings, open_folder_cb=self.show_in_folder
        )

        bottom.addWidget(spec_container)
        bottom.addWidget(self.inspector)
        self.inspector.btn_jump_30s.clicked.connect(self._on_jump_30s)
        self.inspector.btn_jump_peak.clicked.connect(self._on_jump_peak)
        bottom.setStretchFactor(0, 3)
        bottom.setStretchFactor(1, 2)

        splitter.addWidget(bottom)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        ws_layout.addWidget(splitter, 1)

        self.stack.addWidget(workspace)
        root.addWidget(self.stack, 1)
        self.setCentralWidget(central)
        self._restore_window_state()

    def _setup_shortcuts(self):
        QShortcut(QKeySequence("Space"), self, activated=self.inspector.toggle_play)
        QShortcut(QKeySequence("Ctrl+A"), self, activated=self.select_all_visible_rows)
        QShortcut(
            QKeySequence("Ctrl+W"),
            self,
            activated=lambda: self.show_in_folder(self._primary_target_path()),
        )
        QShortcut(QKeySequence("F5"), self, activated=self.reanalyze_selected)
        QShortcut(
            QKeySequence("Ctrl+M"),
            self,
            activated=lambda: self.view_full_spectrogram(self._primary_target_path()),
        )
        QShortcut(QKeySequence("Ctrl+G"), self, activated=self.save_spectrogram_png)
        QShortcut(QKeySequence("Ctrl+E"), self, activated=self.open_export_dialog)
        QShortcut(QKeySequence("Ctrl+O"), self, activated=self.mark_selected_genuine)
        QShortcut(QKeySequence("Del"), self, activated=self.remove_selected_from_list)
        QShortcut(
            QKeySequence("Shift+Del"), self, activated=self.delete_selected_permanently
        )
        QShortcut(QKeySequence("Ctrl+,"), self, activated=self.open_settings)
        QShortcut(QKeySequence("Esc"), self, activated=self.cancel_scan)

    def _apply_styles(self):
        chevron_url = chevron_icon_url()
        self.setStyleSheet(f"""
            QMainWindow, QWidget {{ background-color: #121417; color: #F3F4F6; font-family: "Segoe UI", sans-serif; }}
            QMenuBar {{ background-color: #121417; color: #F3F4F6; border-bottom: 1px solid #2A2F3A; }}
            QMenuBar::item:selected {{ background-color: #1A1D24; }}
            QMenu {{ background-color: #1A1D24; color: #F3F4F6; border: 1px solid #2A2F3A; padding: 4px; }}
            QMenu::item {{ padding: 6px 26px 6px 12px; border-radius: 4px; }}
            QMenu::item:selected {{ background-color: #26303D; }}
            QMenu::separator {{ height: 1px; background-color: #2A2F3A; margin: 4px 8px; }}
            #toolbar {{ background-color: #1A1D24; border: 1px solid #2A2F3A; border-radius: 6px; }}
            QPushButton {{
                background-color: #20242D; color: #F3F4F6;
                border: 1px solid #2A2F3A; border-radius: 5px; padding: 6px 12px;
            }}
            QPushButton:hover {{ border-color: #10B981; }}
            QPushButton:disabled {{ color: #6B7280; }}
            #primaryBtn {{ background-color: #10B981; color: #0B0F0D; font-weight: 700; border: none; }}
            #primaryBtn:hover {{ background-color: #34D399; }}
            #filterPill:checked {{ background-color: #10B981; color: #0B0F0D; font-weight: 700; border-color: #10B981; }}
            QLineEdit, QComboBox {{
                background-color: #1A1D24; color: #F3F4F6;
                border: 1px solid #2A2F3A; border-radius: 5px; padding: 5px 10px;
            }}
            QComboBox QAbstractItemView {{
                background-color: #1F242D; color: #F3F4F6;
                border: 1px solid #10B981;
                border-radius: 6px;
                padding: 4px;
                selection-background-color: #10B981; selection-color: #121417;
                outline: 0;
            }}
            QComboBox::drop-down {{
                subcontrol-origin: padding;
                subcontrol-position: top right;
                width: 24px;
                border-left: 1px solid #2A2F3A;
                border-top-right-radius: 6px;
                border-bottom-right-radius: 6px;
            }}
            QComboBox::down-arrow {{
                image: url("{chevron_url}");
                width: 12px;
                height: 12px;
            }}
            QTableWidget {{
                background-color: #121417; alternate-background-color: #161920;
                gridline-color: #1F242E; border: 1px solid #2A2F3A; border-radius: 6px;
                selection-background-color: #1E3A34; selection-color: #F3F4F6;
            }}
            QTableWidget::item {{ padding: 2px 6px; }}
            QHeaderView::section {{
                background-color: #1A1D24; color: #D1D5DB; font-weight: 600;
                border: none; border-bottom: 1px solid #2A2F3A;
                border-right: 1px solid #222732; padding: 6px 8px;
            }}
            #metricCard {{ background-color: #1A1D24; border: 1px solid #2A2F3A; border-radius: 6px; }}
            #inspectorCard {{ background-color: #1A1D24; border: 1px solid #2A2F3A; border-radius: 8px; }}
            #verdictExplanation {{ color: #D1D5DB; font-size: 12px; border: none; background: transparent; }}
            #metricTitle {{ color: #9CA3AF; font-size: 11px; border: none; background: transparent; }}
            #metricValue {{ color: #F3F4F6; font-size: 15px; font-weight: 700; border: none; background: transparent; }}
            #metaLabel, #hoverLabel {{ color: #9CA3AF; font-size: 11.5px; }}
            #dropIcon {{ font-size: 28px; font-weight: 800; color: #10B981; letter-spacing: 3px; }}
            #emptyTitle {{ font-size: 18px; font-weight: 600; color: #F3F4F6; }}
            #emptySubtitle {{ font-size: 12px; color: #9CA3AF; margin-bottom: 12px; }}
            QStatusBar {{ background-color: #1A1D24; border-top: 1px solid #2A2F3A; color: #9CA3AF; min-height: 26px; padding: 3px 10px; }}
            QProgressBar {{ background-color: #121417; border: 1px solid #2A2F3A; border-radius: 4px; text-align: center; }}
            QProgressBar::chunk {{ background-color: #10B981; }}
            """)

    def apply_language(self):
        lang = self.lang
        self.file_menu.setTitle(tr(lang, "menu_file"))
        self.act_add_files.setText(tr(lang, "action_add_files"))
        self.act_add_folder.setText(tr(lang, "action_add_folder"))
        self.act_settings.setText(tr(lang, "action_settings"))
        self.act_exit.setText(tr(lang, "action_exit"))

        self.help_menu.setTitle(tr(lang, "menu_help"))
        self.act_corrupted_log.setText(tr(lang, "action_corrupted_log"))
        self.act_shortcuts.setText(tr(lang, "action_shortcuts"))

        self.btn_add_files.setText(tr(lang, "btn_add_files"))
        self.btn_add_folder.setText(tr(lang, "btn_add_folder"))
        self.btn_rescan.setText(tr(lang, "btn_rescan_all"))
        self.btn_cancel.setText(tr(lang, "btn_cancel_scan"))
        self.btn_clear.setText(tr(lang, "btn_clear_list"))
        self.btn_export.setText(tr(lang, "btn_export"))
        self.btn_organize.setText(tr(lang, "btn_organize"))
        self.btn_settings.setText(tr(lang, "btn_settings"))

        self.search.setPlaceholderText(tr(lang, "search_placeholder"))
        self.btn_regex.setToolTip(tr(lang, "tip_regex"))
        self.cutoff_filter.setToolTip(tr(lang, "tip_cutoff_filter"))
        cutoff_keys = {"all": "cutoff_all", "lt16": "cutoff_lt16", "16_20": "cutoff_16_20", "20_22": "cutoff_20_22", "gt22": "cutoff_gt22"}
        for i in range(self.cutoff_filter.count()):
            k = cutoff_keys.get(str(self.cutoff_filter.itemData(i)))
            if k:
                self.cutoff_filter.setItemText(i, tr(lang, k))
        self.table.setHorizontalHeaderLabels(
            [
                tr(lang, "col_status"),
                tr(lang, "col_file_name"),
                tr(lang, "col_format"),
                tr(lang, "col_bit_depth"),
                tr(lang, "col_claimed_br"),
                tr(lang, "col_detected_br"),
                tr(lang, "col_cutoff"),
                tr(lang, "col_sample_rate"),
                tr(lang, "col_size"),
            ]
        )
        header_tooltips = {
            3: tr(lang, "tooltip_bits"),
            4: tr(lang, "tooltip_claimed_bitrate"),
            5: tr(lang, "tooltip_detected_bitrate"),
            6: tr(lang, "tooltip_freq_cutoff"),
        }
        for column, tooltip in header_tooltips.items():
            item = self.table.horizontalHeaderItem(column)
            if item is not None:
                item.setToolTip(tooltip)

        self.lbl_palette.setText(tr(lang, "spec_palette"))
        self.lbl_fft.setText(tr(lang, "spec_fft"))
        self.cutoff_chk.setText(tr(lang, "spec_cutoff_line"))
        self.btn_expand.setText(tr(lang, "spec_expand"))

        self.empty_state.apply_language(lang)
        self.inspector.apply_language(lang)
        self.update_filter_counts()
        self.status_label.setText(tr(lang, "status_ready"))

    # --- Drag & Drop ---
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        paths = [
            url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()
        ]
        if paths:
            self.add_paths(paths)

    # --- Adding Files + Immediate Auto-Scan ---
    def add_files(self):
        exts = " ".join(f"*{ext}" for ext in sorted(SUPPORTED_EXTENSIONS))
        files, _ = QFileDialog.getOpenFileNames(
            self,
            tr(self.lang, "btn_add_files"),
            "",
            f"{tr(self.lang, 'file_dialog_audio')} ({exts})",
        )
        if files:
            self.add_paths(files)

    def add_folder(self):
        folder = QFileDialog.getExistingDirectory(self, tr(self.lang, "btn_add_folder"))
        if not folder:
            return
        files = []
        for root, dirs, names in os.walk(folder):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for name in names:
                if Path(name).suffix.lower() in SUPPORTED_EXTENSIONS:
                    files.append(str(Path(root) / name))
        self.add_paths(files)

    def add_paths(self, paths: Iterable[str]):
        added: list[str] = []
        for path in paths:
            source = Path(path)
            if source.is_dir():
                for root, dirs, names in os.walk(source):
                    dirs[:] = [d for d in dirs if not d.startswith(".")]
                    for name in names:
                        if Path(name).suffix.lower() in SUPPORTED_EXTENSIONS:
                            norm = self._add_pending(str(Path(root) / name))
                            if norm:
                                added.append(norm)
            elif source.is_file() and source.suffix.lower() in SUPPORTED_EXTENSIONS:
                norm = self._add_pending(str(source))
                if norm:
                    added.append(norm)

        if not self.results:
            return

        self._refresh_table()
        self.stack.setCurrentIndex(1)

        # Auto-scan newly added files immediately
        if added and not self.scan_manager.is_scanning:
            self.start_scan(target_paths=added)
        elif added:
            for path in added:
                if path not in self._queued_auto_paths:
                    self._queued_auto_paths.append(path)

    def _add_pending(self, path: str) -> str | None:
        normalized = str(Path(path).resolve())
        if normalized in self.results:
            return None
        p = Path(normalized)
        size_mb = p.stat().st_size / (1024 * 1024)
        self.results[normalized] = AudioAnalysisResult(
            file_path=normalized,
            file_name=p.name,
            fmt=p.suffix.lstrip(".").upper(),
            status=AnalysisStatus.PENDING,
            file_size_mb=round(size_mb, 2),
            verdict_note=tr(self.lang, "status_waiting_analysis"),
        )
        return normalized

    def load_sample_test(self):
        fd, temp_path = tempfile.mkstemp(suffix=".wav", prefix="trueaudio_sample_")
        os.close(fd)
        sr = 44100
        t = np.linspace(0, 4.0, sr * 4, endpoint=False, dtype=np.float32)
        wave = (
            0.25 * np.sin(2 * np.pi * 440.0 * t)
            + 0.15 * np.sin(2 * np.pi * 12000.0 * t)
            + 0.08 * np.sin(2 * np.pi * 20800.0 * t)
        ).astype(np.float32)
        sf.write(temp_path, np.column_stack((wave, wave)), sr)
        self._temp_files.append(temp_path)
        self.add_paths([temp_path])

    def clear_list(self):
        self.cancel_scan()
        self.inspector.stop_and_clear()
        self.results.clear()
        self._pending_ui_updates.clear()
        self._row_by_path.clear()
        self.selected_path = None
        self.table.setRowCount(0)
        self.spectrogram.clear_cache()
        self.spectrogram.clear_plot(tr(self.lang, "spec_empty"))
        self.inspector.show_empty()
        self.update_filter_counts()
        self._show_empty_state()

    def _show_empty_state(self):
        self.stack.setCurrentIndex(0)

    # --- Batch Scan + 150ms Throttled UI Updates ---
    def _build_config(self) -> AnalysisConfig:
        return AnalysisConfig(
            strictness=self.settings["strictness"],
            min_cutoff_khz=self.settings["min_cutoff_khz"],
            detect_upsampled_hires=self.settings["detect_upsampled_hires"],
            fft_size=self.settings["fft_size"],
        )

    def start_scan(self, target_paths: list[str] | None = None):
        paths = target_paths if target_paths is not None else list(self.results.keys())
        if not paths:
            self.status_label.setText(tr(self.lang, "status_add_first"))
            return
        if self.scan_manager.is_scanning:
            self.status_label.setText(tr(self.lang, "status_already_scanning"))
            return

        for path in paths:
            if path in self.results:
                self.results[path].status = AnalysisStatus.PENDING
                self.results[path].verdict_note = tr(
                    self.lang, "status_waiting_analysis"
                )
                self._pending_ui_updates[path] = self.results[path]

        self._scan_batch_paths = list(paths)
        self._scan_started_at = time.perf_counter()
        self._flush_pending_updates()

        self.progress_bar.setRange(0, len(paths))
        self.progress_bar.setValue(0)
        self.progress_bar.show()
        self.btn_rescan.hide()
        self.btn_cancel.show()
        self.status_label.setText(tr(self.lang, "status_scan_started"))
        self._flush_timer.start()
        self.scan_manager.start_batch(paths, self._build_config())

    def reanalyze_selected(self):
        paths = self._selected_paths()
        if not paths:
            self.status_label.setText(tr(self.lang, "status_no_selection"))
            return
        self.start_scan(target_paths=paths)

    def cancel_scan(self):
        if self.scan_manager.is_scanning:
            self.scan_manager.cancel()
        self._flush_timer.stop()
        self._flush_pending_updates()
        self.btn_cancel.hide()
        self.btn_rescan.show()

    def _scan_progress(self, done: int, total: int, current: str):
        self._pending_progress = (done, total, current)

    def _scan_finished(self, cancelled: bool):
        self._flush_timer.stop()
        self._flush_pending_updates()
        self.progress_bar.hide()
        self.btn_cancel.hide()
        self.btn_rescan.show()
        self.status_label.setText(
            tr(
                self.lang,
                "status_scan_cancelled" if cancelled else "status_scan_complete",
            )
        )
        self._on_selection_changed()

        if not cancelled and self._scan_batch_paths:
            elapsed = max(0.0, time.perf_counter() - self._scan_started_at)
            batch = [
                self.results[p] for p in self._scan_batch_paths if p in self.results
            ]
            genuine = sum(1 for r in batch if r.status == AnalysisStatus.GENUINE)
            fake = sum(1 for r in batch if r.status == AnalysisStatus.FAKE)
            warning = sum(1 for r in batch if r.status == AnalysisStatus.WARNING)
            corrupted = sum(1 for r in batch if r.status == AnalysisStatus.CORRUPTED)
            summary = ScanSummaryDialog(
                total=len(batch),
                genuine=genuine,
                fake=fake,
                warning=warning,
                corrupted=corrupted,
                elapsed_sec=elapsed,
                language=self.lang,
                parent=self,
            )
            summary.exec()

        if cancelled:
            self._queued_auto_paths.clear()
        elif self._queued_auto_paths:
            queued = list(self._queued_auto_paths)
            self._queued_auto_paths.clear()
            QTimer.singleShot(0, lambda: self.start_scan(target_paths=queued))

    def _analysis_result(self, result: AudioAnalysisResult):
        self.results[result.file_path] = result
        self._pending_ui_updates[result.file_path] = result
        if not self._flush_timer.isActive():
            self._flush_timer.start()

    def _populate_row(self, row: int, path: str, result: AudioAnalysisResult):
        # Col 0: Semantic Color-Coded Status Badge
        fg, bg = STATUS_STYLE_MAP.get(result.status.value, STATUS_STYLE_MAP["PENDING"])
        status_item = self.table.item(row, 0)
        if status_item is None:
            status_item = QTableWidgetItem()
            status_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            status_item.setFont(BOLD_FONT)
            status_item.setData(Qt.ItemDataRole.UserRole, path)
            self.table.setItem(row, 0, status_item)
        status_item.setText(f"  {result.status.value}  ")
        status_item.setForeground(fg)
        status_item.setBackground(bg)

        is_transcode = result.status == AnalysisStatus.FAKE or (
            result.detected_bitrate_kbps > 0
            and result.claimed_bitrate_kbps > 0
            and result.detected_bitrate_kbps < result.claimed_bitrate_kbps
        )

        values = [
            result.file_name,
            result.fmt,
            f"{result.bit_depth}-bit" if result.bit_depth else "—",
            (
                f"{result.claimed_bitrate_kbps} kbps"
                if result.claimed_bitrate_kbps
                else "—"
            ),
            (
                f"{result.detected_bitrate_kbps} kbps"
                if result.detected_bitrate_kbps
                else "—"
            ),
            f"{result.freq_cutoff_khz:.1f} kHz" if result.freq_cutoff_khz else "—",
            f"{result.sample_rate_hz:,} Hz" if result.sample_rate_hz else "—",
            f"{result.file_size_mb:.2f} MB",
        ]
        for col, val in enumerate(values, start=1):
            item = self.table.item(row, col)
            if item is None:
                item = QTableWidgetItem(str(val))
                item.setData(Qt.ItemDataRole.UserRole, path)
                if col in (3, 4, 5, 6, 7, 8):
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                    )
                    item.setFont(MONO_FONT)
                elif col == 2:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(row, col, item)
            else:
                item.setText(str(val))

            # Highlight Detected Bitrate (col 5) in bold Crimson Red on fake/mismatch
            if col == 5:
                if is_transcode:
                    item.setForeground(QColor("#EF4444"))
                    item.setFont(BOLD_MONO_FONT)
                else:
                    item.setForeground(QColor("#F3F4F6"))
                    item.setFont(MONO_FONT)

    def _flush_pending_updates(self):
        if not self._pending_ui_updates and self._pending_progress is None:
            if not self.scan_manager.is_scanning:
                self._flush_timer.stop()
            return

        batch = self._pending_ui_updates
        self._pending_ui_updates = {}
        progress = self._pending_progress
        self._pending_progress = None

        if batch:
            was_sorting = self.table.isSortingEnabled()
            self.table.setUpdatesEnabled(False)
            self.table.setSortingEnabled(False)
            try:
                for path, result in batch.items():
                    row = self._row_by_path.get(path)
                    if row is None or row >= self.table.rowCount():
                        row = self.table.rowCount()
                        self.table.insertRow(row)
                        self._row_by_path[path] = row
                    else:
                        c0 = self.table.item(row, 0)
                        if c0 is None or c0.data(Qt.ItemDataRole.UserRole) != path:
                            self._rebuild_row_index()
                            row = self._row_by_path.get(path)
                            if row is None:
                                row = self.table.rowCount()
                                self.table.insertRow(row)
                                self._row_by_path[path] = row
                    self._populate_row(row, path, result)
            finally:
                self.table.setSortingEnabled(was_sorting)
                self.table.setUpdatesEnabled(True)

            if was_sorting:
                self._rebuild_row_index()
            self.apply_filters()
            self.update_filter_counts()

        if progress is not None:
            done, total, current = progress
            self.progress_bar.setValue(done)
            self.status_label.setText(
                tr(self.lang, "status_scanning", done=done, total=total, name=current)
            )

    def _rebuild_row_index(self):
        self._row_by_path.clear()
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is not None:
                path = item.data(Qt.ItemDataRole.UserRole)
                if path:
                    self._row_by_path[path] = row

    def _refresh_table(self):
        was_sorting = self.table.isSortingEnabled()
        self.table.setUpdatesEnabled(False)
        self.table.setSortingEnabled(False)
        try:
            self.table.setRowCount(0)
            self._row_by_path.clear()
            for row, (path, result) in enumerate(self.results.items()):
                self.table.insertRow(row)
                self._populate_row(row, path, result)
                self._row_by_path[path] = row
        finally:
            self.table.setSortingEnabled(was_sorting)
            self.table.setUpdatesEnabled(True)

        if was_sorting:
            self._rebuild_row_index()
        self.apply_filters()
        self.update_filter_counts()

    # --- Filtering ---
    def apply_filters(self):
        raw_query = self.search.text().strip()
        use_regex = self.btn_regex.isChecked()
        compiled_rx = None
        if use_regex and raw_query:
            try:
                compiled_rx = re.compile(raw_query, re.IGNORECASE)
                self.search.setStyleSheet("")
            except re.error:
                self.search.setStyleSheet("QLineEdit { border: 1px solid #EF4444; }")
                return
        else:
            self.search.setStyleSheet("")

        query_lower = raw_query.lower()
        cutoff_mode = str(self.cutoff_filter.currentData() or "all")

        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if not item:
                continue
            path = item.data(Qt.ItemDataRole.UserRole)
            result = self.results.get(path)
            if not result:
                continue

            if not raw_query:
                text_match = True
            elif compiled_rx is not None:
                haystack = f"{result.file_name} {result.fmt} {result.sample_rate_hz} {result.file_path}"
                text_match = bool(compiled_rx.search(haystack))
            else:
                text_match = (
                    query_lower in result.file_name.lower()
                    or query_lower in result.fmt.lower()
                    or query_lower in str(result.sample_rate_hz)
                )

            filter_match = (
                self.active_filter == "All"
                or result.status.value == self.active_filter.upper()
            )

            ck = float(result.freq_cutoff_khz or 0.0)
            if cutoff_mode == "lt16":
                cutoff_match = 0.0 < ck < 16.0
            elif cutoff_mode == "16_20":
                cutoff_match = 16.0 <= ck < 20.0
            elif cutoff_mode == "20_22":
                cutoff_match = 20.0 <= ck <= 22.0
            elif cutoff_mode == "gt22":
                cutoff_match = ck > 22.0
            else:
                cutoff_match = True

            self.table.setRowHidden(
                row, not (text_match and filter_match and cutoff_match)
            )

    def _set_filter(self, name: str):
        self.active_filter = name
        for key, btn in self.filter_buttons.items():
            btn.setChecked(key == name)
        self.apply_filters()

    def update_filter_counts(self):
        counts = {"GENUINE": 0, "FAKE": 0, "WARNING": 0, "CORRUPTED": 0}
        for result in self.results.values():
            if result.status.value in counts:
                counts[result.status.value] += 1
        lang = self.lang
        mapping = {
            "All": (tr(lang, "filter_all"), len(self.results)),
            "Genuine": (tr(lang, "filter_genuine"), counts["GENUINE"]),
            "Fake": (tr(lang, "filter_fake"), counts["FAKE"]),
            "Warning": (tr(lang, "filter_warning"), counts["WARNING"]),
            "Corrupted": (tr(lang, "filter_corrupted"), counts["CORRUPTED"]),
        }
        for key, (label, count) in mapping.items():
            self.filter_buttons[key].setText(f"{label} {count}")

    # --- Pure Native Multi-Row Selection ---
    def _selected_rows(self) -> list[int]:
        return sorted(idx.row() for idx in self.table.selectionModel().selectedRows())

    def _selected_paths(self) -> list[str]:
        paths: list[str] = []
        for row in self._selected_rows():
            item = self.table.item(row, 0)
            if item:
                path = item.data(Qt.ItemDataRole.UserRole)
                if path:
                    paths.append(path)
        return paths

    def _primary_target_path(self) -> str | None:
        paths = self._selected_paths()
        return paths[0] if paths else self.selected_path

    def select_all_visible_rows(self):
        sel = self.table.selectionModel()
        sel.clearSelection()
        model = self.table.model()
        for row in range(self.table.rowCount()):
            if not self.table.isRowHidden(row):
                sel.select(
                    model.index(row, 0),
                    QItemSelectionModel.SelectionFlag.Select
                    | QItemSelectionModel.SelectionFlag.Rows,
                )

    def _on_selection_changed(self, *_args):
        paths = self._selected_paths()
        if len(paths) >= 2:
            self._selection_timer.stop()
            self._pending_track = None
            self._spec_request_id += 1
            self.inspector.show_batch(
                [self.results[p] for p in paths if p in self.results]
            )
        elif len(paths) == 1:
            res = self.results.get(paths[0])
            if res:
                self.selected_path = res.file_path
                # Update lightweight metadata/verdict immediately (zero UI freeze)
                self.inspector.show_track(res, defer_audio=True)
                self._pending_track = res
                self._selection_timer.start()
        else:
            self._selection_timer.stop()
            self._pending_track = None
            self._spec_request_id += 1
            self.selected_path = None
            self.inspector.show_empty()
            self.spectrogram.clear_plot(tr(self.lang, "spec_empty"))

    def _flush_deferred_selection(self):
        res = self._pending_track
        if res is None or res.file_path != self.selected_path:
            return
        self.inspector.load_audio_source(res.file_path)
        self._render_current_spectrogram(res)

    def _render_current_spectrogram(self, result: AudioAnalysisResult):
        self._spec_request_id += 1
        req_id = self._spec_request_id
        fft_size = int(self.fft_box.currentText())
        palette = self.palette_box.currentText()
        show_cutoff = self.cutoff_chk.isChecked()

        if result.status == AnalysisStatus.CORRUPTED:
            self.spectrogram.clear_plot(tr(self.lang, "verdict_corrupted"))
            return

        if self.spectrogram.has_cached(result.file_path, fft_size):
            self.spectrogram.render_track(
                result.file_path,
                cutoff_khz=result.freq_cutoff_khz,
                status=result.status,
                fft_size=fft_size,
                palette=palette,
                show_cutoff_line=show_cutoff,
            )
            return

        self.spectrogram.clear_plot(tr(self.lang, "spec_loading"))
        task = _SpectrogramTask(req_id, result.file_path, fft_size)
        task.signals.finished.connect(self._on_spectrogram_ready)
        QThreadPool.globalInstance().start(task)

    def _on_spectrogram_ready(
        self, req_id: int, file_path: str, fft_size: int, data, error_msg: str
    ):
        if req_id != self._spec_request_id or file_path != self.selected_path:
            return
        if error_msg or data is None:
            self.spectrogram.clear_plot(f"Spectrogram error: {error_msg}")
            return
        self.spectrogram.store_cache(file_path, fft_size, data)
        result = self.results.get(file_path)
        if not result:
            return
        self.spectrogram.render_precomputed(
            data,
            cutoff_khz=result.freq_cutoff_khz,
            status=result.status,
            palette=self.palette_box.currentText(),
            show_cutoff_line=self.cutoff_chk.isChecked(),
        )

    def _on_spec_option_changed(self, *_args):
        if self.selected_path and self.selected_path in self.results:
            self._render_current_spectrogram(self.results[self.selected_path])

    def _on_spec_hover(self, freq_khz: float, time_sec: float, db_level: float):
        mins = int(time_sec // 60)
        secs = int(time_sec % 60)
        self.hover_label.setText(
            tr(
                self.lang,
                "spec_hover",
                freq=freq_khz,
                time_str=f"{mins}:{secs:02d}",
                db=db_level,
            )
        )

    # --- Rich Context Menu ---
    def show_context_menu(self, position):
        row = self.table.rowAt(position.y())
        if row < 0:
            return
        clicked_item = self.table.item(row, 0)
        clicked_path = (
            clicked_item.data(Qt.ItemDataRole.UserRole) if clicked_item else None
        )
        if row not in self._selected_rows():
            self.table.selectRow(row)

        lang = self.lang
        menu = QMenu(self)

        a_open = menu.addAction(tr(lang, "ctx_open_folder"))
        a_open.setShortcut("Ctrl+W")
        a_open.triggered.connect(lambda: self.show_in_folder(clicked_path))

        a_play = menu.addAction(tr(lang, "ctx_play_pause"))
        a_play.setShortcut("Space")
        a_play.triggered.connect(self.inspector.toggle_play)

        a_reanalyze = menu.addAction(tr(lang, "ctx_reanalyze"))
        a_reanalyze.setShortcut("F5")
        a_reanalyze.triggered.connect(self.reanalyze_selected)
        menu.addSeparator()

        a_spec = menu.addAction(tr(lang, "ctx_full_spec"))
        a_spec.setShortcut("Ctrl+M")
        a_spec.triggered.connect(lambda: self.view_full_spectrogram(clicked_path))

        a_save_png = menu.addAction(tr(lang, "ctx_save_spec"))
        a_save_png.setShortcut("Ctrl+G")
        a_save_png.triggered.connect(self.save_spectrogram_png)

        a_ab = menu.addAction(tr(lang, "ctx_compare_ab"))
        a_ab.triggered.connect(lambda: self.compare_ab(clicked_path))
        menu.addSeparator()

        a_export = menu.addAction(tr(lang, "ctx_export_selected"))
        a_export.setShortcut("Ctrl+E")
        a_export.triggered.connect(self.open_export_dialog)

        a_mark = menu.addAction(tr(lang, "ctx_mark_genuine"))
        a_mark.setShortcut("Ctrl+O")
        a_mark.triggered.connect(self.mark_selected_genuine)

        a_org = menu.addAction(tr(lang, "ctx_organize"))
        a_org.triggered.connect(self.organize_selected)
        menu.addSeparator()

        a_remove = menu.addAction(tr(lang, "ctx_remove_list"))
        a_remove.setShortcut("Del")
        a_remove.triggered.connect(self.remove_selected_from_list)
        menu.addSeparator()

        a_trash = menu.addAction(tr(lang, "ctx_trash"))
        a_trash.triggered.connect(self.trash_selected_files)

        a_del = menu.addAction(tr(lang, "ctx_delete_perm"))
        a_del.setShortcut("Shift+Del")
        a_del.triggered.connect(self.delete_selected_permanently)

        menu.exec(self.table.viewport().mapToGlobal(position))

    # --- File Actions ---
    def show_in_folder(self, path: str | None):
        if not path:
            return
        source = Path(path)
        if not source.exists():
            return
        system = platform.system()
        if system == "Windows":
            subprocess.Popen(["explorer", "/select,", str(source)])
        elif system == "Darwin":
            subprocess.Popen(["open", "-R", str(source)])
        else:
            subprocess.Popen(["xdg-open", str(source.parent)])

    def view_full_spectrogram(self, path: str | None):
        if not path:
            return
        result = self.results.get(path)
        if not result:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(
            f"{tr(self.lang, 'dlg_full_spectrogram')} — {result.file_name}"
        )
        dialog.resize(1120, 640)
        layout = QVBoxLayout(dialog)
        canvas = SpectrogramCanvas()
        layout.addWidget(canvas, 1)
        canvas.render_track(
            result.file_path,
            cutoff_khz=result.freq_cutoff_khz,
            status=result.status,
            fft_size=int(self.fft_box.currentText()),
            palette=self.palette_box.currentText(),
            show_cutoff_line=self.cutoff_chk.isChecked(),
        )
        dialog.exec()

    def save_spectrogram_png(self):
        path = self._primary_target_path()
        if not path or path not in self.results:
            self.status_label.setText(tr(self.lang, "status_no_selection"))
            return
        result = self.results[path]
        default_name = f"{Path(result.file_name).stem}_spectrogram.png"
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            tr(self.lang, "ctx_save_spec"),
            str(Path(self.settings["export_dir"]) / default_name),
            tr(self.lang, "file_filter_png"),
        )
        if not out_path:
            return
        self._render_current_spectrogram(result)
        saved = self.spectrogram.save_png(out_path)
        self.status_label.setText(tr(self.lang, "status_saved_png", path=saved))

    def compare_ab(self, left_path: str | None):
        targets = self._selected_paths()
        if len(targets) >= 2:
            left, right = targets[0], targets[1]
        elif left_path:
            others = [p for p in self.results.keys() if p != left_path]
            if not others:
                return
            left, right = left_path, others[0]
        else:
            return
        dialog = ABComparisonDialog(left, right, language=self.lang, parent=self)
        dialog.exec()

    def mark_selected_genuine(self):
        paths = self._selected_paths()
        if not paths:
            self.status_label.setText(tr(self.lang, "status_no_selection"))
            return
        for path in paths:
            res = self.results.get(path)
            if res:
                res.status = AnalysisStatus.GENUINE
                res.verdict_note = tr(self.lang, "verdict_marked_genuine")
                self._pending_ui_updates[path] = res
        self._flush_pending_updates()
        self._on_selection_changed()
        self.status_label.setText(
            tr(self.lang, "status_marked_genuine", count=len(paths))
        )

    def organize_selected(self):
        paths = self._selected_paths()
        if not paths:
            QMessageBox.information(
                self,
                tr(self.lang, "warn_no_sel_title"),
                tr(self.lang, "warn_no_sel_body"),
            )
            return

        status_map = {p: self.results[p].status for p in paths if p in self.results}
        dialog = OrganizeByStatusDialog(
            paths,
            self.settings["quarantine_dir"],
            status_map,
            language=self.lang,
            parent=self,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        str_status = {p: s.value for p, s in status_map.items()}
        self.inspector.release_if_loaded(paths)
        moved, errors = organize_by_status(
            paths,
            dialog.base_dir_edit.text(),
            str_status,
            tag_fake=dialog.tag_fake.isChecked(),
        )
        if dialog.remove_from_table.isChecked():
            for old_path, _new_path in moved:
                self.results.pop(old_path, None)
            self._after_rows_removed()
        else:
            for old_path, new_path in moved:
                res = self.results.pop(old_path, None)
                if res:
                    res.file_path = new_path
                    res.file_name = Path(new_path).name
                    self.results[new_path] = res
            self._refresh_table()

        msg = tr(self.lang, "status_organized", count=len(moved))
        if errors:
            msg += tr(self.lang, "status_failed_suffix", count=len(errors))
        self.status_label.setText(msg)

    def remove_selected_from_list(self):
        """Remove selected rows from UI table only without touching files on disk."""
        paths = self._selected_paths()
        if not paths:
            return
        self.inspector.release_if_loaded(paths)
        for path in paths:
            self.results.pop(path, None)
        self._after_rows_removed()
        self.status_label.setText(
            tr(self.lang, "status_removed_list", count=len(paths))
        )

    def trash_selected_files(self):
        paths = self._selected_paths()
        if not paths:
            QMessageBox.information(
                self,
                tr(self.lang, "warn_no_sel_title"),
                tr(self.lang, "warn_no_sel_body"),
            )
            return
        try:
            self.inspector.release_if_loaded(paths)
            trashed, errors = move_to_recycle_bin(paths)
        except Exception as exc:
            QMessageBox.warning(
                self,
                tr(self.lang, "warn_recycle_title"),
                str(exc),
            )
            return
        for path in trashed:
            self.results.pop(path, None)
        self._after_rows_removed()
        msg = tr(self.lang, "status_trashed", count=len(trashed))
        if errors:
            msg += tr(self.lang, "status_failed_suffix", count=len(errors))
        self.status_label.setText(msg)

    def delete_selected_permanently(self):
        paths = self._selected_paths()
        if not paths:
            QMessageBox.information(
                self,
                tr(self.lang, "warn_no_sel_title"),
                tr(self.lang, "warn_no_sel_body"),
            )
            return
        dialog = PermanentDeleteDialog(paths, language=self.lang, parent=self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self.inspector.release_if_loaded(paths)
        deleted, errors = delete_permanently(paths)
        for path in deleted:
            self.results.pop(path, None)
        self._after_rows_removed()
        msg = tr(self.lang, "status_deleted", count=len(deleted))
        if errors:
            msg += tr(self.lang, "status_failed_suffix", count=len(errors))
        self.status_label.setText(msg)

    def _after_rows_removed(self):
        if self.selected_path and self.selected_path not in self.results:
            self.selected_path = None
        self._refresh_table()
        if not self.results:
            self.inspector.show_empty()
            self.spectrogram.clear_plot(tr(self.lang, "spec_empty"))
            self._show_empty_state()
        else:
            self._on_selection_changed()

    # --- Dialogs ---
    def open_export_dialog(self):
        targets = self._selected_paths()
        dialog = ExportDialog(
            default_format=self.settings["export_format"],
            default_dir=self.settings["export_dir"],
            language=self.lang,
            has_selection=bool(targets),
            parent=self,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        fmt = dialog.format_box.currentText()
        scope = dialog.scope_box.currentData()
        items = (
            [self.results[p] for p in targets if p in self.results]
            if scope == "selected" and targets
            else list(self.results.values())
        )
        if not items:
            return
        ext = "m3u8" if fmt == "M3U" else fmt.lower()
        out_path = Path(dialog.path.text()) / f"trueaudio_export.{ext}"
        saved = export_report(items, str(out_path), fmt)
        self.status_label.setText(tr(self.lang, "status_exported", path=saved))

    def open_settings(self):
        dialog = SettingsDialog(self.settings, parent=self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        values = dialog.values()
        device = values.pop("audio_output_device", None)
        self.settings.update(values)

        for key, val in self.settings.items():
            self._qsettings.setValue(key, val)

        self.scan_manager.set_max_threads(self.settings["worker_threads"])
        self.inspector.apply_output_device(device)
        self.inspector.volume.setValue(int(self.settings["preview_volume"]))
        self.palette_box.setCurrentText(self.settings["palette"])
        self.fft_box.setCurrentText(str(self.settings["fft_size"]))
        self.cutoff_chk.setChecked(self.settings["show_cutoff_line"])
        self.apply_language()

        if self.selected_path and self.selected_path in self.results:
            self._render_current_spectrogram(self.results[self.selected_path])

    def open_corrupted_log(self):
        corrupted = [
            r for r in self.results.values() if r.status == AnalysisStatus.CORRUPTED
        ]
        dialog = CorruptedFilesDialog(corrupted, language=self.lang, parent=self)
        dialog.exec()

    def open_shortcuts(self):
        dialog = ShortcutsDialog(language=self.lang, parent=self)
        dialog.exec()

    def _on_jump_30s(self):
        cur = self.inspector._current_result
        if not cur:
            return
        dur = float(cur.duration_sec or 0.0)
        target = 30.0 if dur <= 0.0 or dur >= 35.0 else dur / 3.0
        self.inspector.jump_and_play(target)

    def _on_jump_peak(self):
        cur = self.inspector._current_result
        if not cur:
            return
        peak_sec = self.spectrogram.get_peak_energy_time_sec()
        if peak_sec is None:
            dur = float(cur.duration_sec or 0.0)
            peak_sec = dur / 2.0 if dur > 0.0 else 30.0
        self.inspector.jump_and_play(peak_sec)

    def _restore_window_state(self):
        geom = self._qsettings.value("window_geometry")
        if geom is not None:
            self.restoreGeometry(geom)
        main_sp = self._qsettings.value("main_splitter_state")
        if main_sp is not None and hasattr(self, "_main_splitter"):
            self._main_splitter.restoreState(main_sp)
        bottom_sp = self._qsettings.value("bottom_splitter_state")
        if bottom_sp is not None and hasattr(self, "_bottom_splitter"):
            self._bottom_splitter.restoreState(bottom_sp)

    def closeEvent(self, event):
        self._qsettings.setValue("window_geometry", self.saveGeometry())
        if hasattr(self, "_main_splitter"):
            self._qsettings.setValue("main_splitter_state", self._main_splitter.saveState())
        if hasattr(self, "_bottom_splitter"):
            self._qsettings.setValue("bottom_splitter_state", self._bottom_splitter.saveState())
        self.cancel_scan()
        for temp in self._temp_files:
            try:
                if os.path.exists(temp):
                    os.remove(temp)
            except OSError:
                pass
        super().closeEvent(event)
