"""
Zero-leak interactive Matplotlib spectrogram canvas for PyQt6.
Uses a single persistent Figure/Axes, streaming downsampled float32 matrices
(capped at 1,200 time slices), fixed readable margins, and a strict 3-track LRU cache.
"""

from __future__ import annotations

import gc
from collections import OrderedDict
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from PyQt6.QtCore import pyqtSignal

from core.analyzer import DEFAULT_BLOCKSIZE, AnalysisStatus, iter_audio_chunks

EMERALD_CMAP = LinearSegmentedColormap.from_list(
    "trueaudio_emerald",
    ["#0D0F13", "#064E3B", "#059669", "#10B981", "#6EE7B7", "#ECFDF5"],
)

PALETTE_MAP = {
    "inferno": "inferno",
    "viridis": "viridis",
    "emerald": EMERALD_CMAP,
    "gray": "gray",
}

MAX_TIME_SLICES = 1200
MAX_CACHE_SIZE = 3


def _compute_downsampled_spectrogram(
    file_path: str,
    fft_size: int = 4096,
    max_time_slices: int = MAX_TIME_SLICES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    path = Path(file_path)
    nfft = max(256, int(fft_size))
    hop = nfft // 2
    window = np.hanning(nfft).astype(np.float32)

    carry = np.empty(0, dtype=np.float32)
    sample_rate = 0
    total_frames = 0
    columns: list[np.ndarray] = []

    for chunk, sr, _ in iter_audio_chunks(path, blocksize=DEFAULT_BLOCKSIZE):
        if sample_rate == 0:
            sample_rate = sr
        total_frames += chunk.shape[0]
        mono = np.mean(chunk, axis=1, dtype=np.float32)
        del chunk

        buf = np.concatenate((carry, mono)) if carry.size else mono
        n = buf.shape[0]

        if n >= nfft:
            num_frames = 1 + (n - nfft) // hop
            stride = buf.strides[0]
            frames = np.lib.stride_tricks.as_strided(
                buf,
                shape=(num_frames, nfft),
                strides=(hop * stride, stride),
            )
            batch = 32
            for start in range(0, num_frames, batch):
                sub = frames[start : start + batch] * window
                mag = np.abs(np.fft.rfft(sub, axis=1)).astype(np.float32)
                for row in mag:
                    columns.append(row)
                del sub, mag

            carry = buf[num_frames * hop :].copy()
        else:
            carry = buf.copy()

        while len(columns) > max_time_slices * 2:
            folded: list[np.ndarray] = []
            limit = len(columns) - (len(columns) % 2)
            for idx in range(0, limit, 2):
                folded.append(np.maximum(columns[idx], columns[idx + 1]))
            columns = folded

        if buf is not mono:
            del buf
        del mono

    if sample_rate <= 0:
        raise ValueError("Audio file contains no readable PCM frames.")

    if not columns:
        if carry.size < 256:
            raise ValueError("Audio clip is too short to compute a spectrogram.")
        nfft = 2 ** int(np.floor(np.log2(carry.size)))
        win = np.hanning(nfft).astype(np.float32)
        mag = np.abs(np.fft.rfft(carry[:nfft] * win)).astype(np.float32)
        columns = [mag]

    raw_mat = np.column_stack(columns).astype(np.float32, copy=False)
    del columns, carry

    n_freqs, n_cols = raw_mat.shape
    if n_cols > max_time_slices:
        edges = np.linspace(0, n_cols, max_time_slices + 1, dtype=int)
        pooled = np.empty((n_freqs, max_time_slices), dtype=np.float32)
        for i in range(max_time_slices):
            a, b = edges[i], max(edges[i] + 1, edges[i + 1])
            pooled[:, i] = np.max(raw_mat[:, a:b], axis=1)
        del raw_mat
        raw_mat = pooled
        n_cols = max_time_slices

    np.maximum(raw_mat, 1e-10, out=raw_mat)
    np.log10(raw_mat, out=raw_mat)
    raw_mat *= 20.0
    peak_db = float(np.max(raw_mat)) if raw_mat.size else 0.0
    raw_mat -= peak_db
    np.clip(raw_mat, -96.0, 0.0, out=raw_mat)

    duration_sec = max(1.0, total_frames / float(sample_rate))
    times = np.linspace(0.0, duration_sec, n_cols, dtype=np.float32)
    freqs_khz = (np.fft.rfftfreq(nfft, d=1.0 / sample_rate) / 1000.0).astype(np.float32)
    nyquist_khz = sample_rate / 2000.0

    return raw_mat, freqs_khz, times, nyquist_khz


class SpectrogramCanvas(FigureCanvas):
    """Dark-mode interactive spectrogram widget with persistent Figure/Axes and LRU cache."""

    hovered = pyqtSignal(float, float, float)

    def __init__(self, parent=None, dpi: int = 100):
        self.fig = Figure(figsize=(7.5, 3.2), dpi=dpi, facecolor="#0D0F13")
        super().__init__(self.fig)
        self.setParent(parent)

        self.ax = self.fig.add_subplot(111)
        self._cbar = None
        self._last_sxx_db: np.ndarray | None = None
        self._last_freqs_khz: np.ndarray | None = None
        self._last_times: np.ndarray | None = None

        self._cache: OrderedDict[
            tuple[str, int], tuple[np.ndarray, np.ndarray, np.ndarray, float]
        ] = OrderedDict()

        self.palette = "inferno"
        self.fft_size = 4096
        self.show_cutoff_line = True

        self.setMinimumHeight(220)
        self._apply_empty_style()
        self.mpl_connect("motion_notify_event", self._on_mouse_move)

    def _remove_colorbar(self):
        if self._cbar is not None:
            try:
                self._cbar.remove()
            except Exception:
                pass
            self._cbar = None

    def _apply_empty_style(
        self, message: str = "Select a track to render its frequency spectrogram"
    ):
        self._remove_colorbar()
        self.ax.clear()
        self.ax.set_facecolor("#0D0F13")
        self.ax.text(
            0.5,
            0.5,
            message,
            color="#9CA3AF",
            fontsize=9.5,
            ha="center",
            va="center",
            transform=self.ax.transAxes,
            fontfamily="sans-serif",
        )
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        for spine in self.ax.spines.values():
            spine.set_color("#2A2F3A")
        self.fig.subplots_adjust(left=0.15, right=0.94, top=0.94, bottom=0.16)
        self.draw_idle()

    def clear_plot(self, message: str = "No track selected"):
        self._last_sxx_db = None
        self._last_freqs_khz = None
        self._last_times = None
        self._apply_empty_style(message)

    def clear_cache(self):
        self._cache.clear()
        gc.collect()

    def save_png(self, output_path: str, dpi: int = 160) -> str:
        """Save the currently rendered spectrogram figure to a PNG file."""
        target = Path(output_path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(
            str(target),
            dpi=dpi,
            facecolor="#0D0F13",
            edgecolor="none",
        )
        return str(target)

    def has_cached(self, file_path: str, fft_size: int) -> bool:
        return (file_path, int(fft_size)) in self._cache

    def store_cache(
        self,
        file_path: str,
        fft_size: int,
        data: tuple[np.ndarray, np.ndarray, np.ndarray, float],
    ) -> None:
        key = (file_path, int(fft_size))
        self._cache[key] = data
        self._cache.move_to_end(key)
        while len(self._cache) > MAX_CACHE_SIZE:
            _, evicted = self._cache.popitem(last=False)
            del evicted
            gc.collect()

    def _get_or_compute(
        self, file_path: str, fft_size: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        key = (file_path, int(fft_size))
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        data = _compute_downsampled_spectrogram(file_path, fft_size=int(fft_size))
        self.store_cache(file_path, fft_size, data)
        return data

    def render_precomputed(
        self,
        data: tuple[np.ndarray, np.ndarray, np.ndarray, float],
        cutoff_khz: float = 0.0,
        status: AnalysisStatus = AnalysisStatus.GENUINE,
        palette: str | None = None,
        show_cutoff_line: bool | None = None,
        max_khz: float | None = None,
    ):
        if palette is not None:
            self.palette = palette
        if show_cutoff_line is not None:
            self.show_cutoff_line = show_cutoff_line
        normalized_db, frequencies_khz, times, nyquist_khz = data
        self._draw_matrix(
            normalized_db,
            frequencies_khz,
            times,
            nyquist_khz,
            cutoff_khz=cutoff_khz,
            status=status,
            max_khz=max_khz,
        )

    def render_track(
        self,
        file_path: str,
        cutoff_khz: float = 0.0,
        status: AnalysisStatus = AnalysisStatus.GENUINE,
        fft_size: int | None = None,
        palette: str | None = None,
        show_cutoff_line: bool | None = None,
        max_khz: float | None = None,
    ):
        if fft_size is not None:
            self.fft_size = int(fft_size)
        if palette is not None:
            self.palette = palette
        if show_cutoff_line is not None:
            self.show_cutoff_line = show_cutoff_line

        if status == AnalysisStatus.CORRUPTED:
            self.clear_plot("Unable to render spectrum: file is corrupted")
            return

        try:
            normalized_db, frequencies_khz, times, nyquist_khz = self._get_or_compute(
                file_path, self.fft_size
            )
        except Exception as exc:
            self.clear_plot(f"Spectrogram decode error: {exc}")
            return

        self._draw_matrix(
            normalized_db,
            frequencies_khz,
            times,
            nyquist_khz,
            cutoff_khz=cutoff_khz,
            status=status,
            max_khz=max_khz,
        )

    def _draw_matrix(
        self,
        normalized_db: np.ndarray,
        frequencies_khz: np.ndarray,
        times: np.ndarray,
        nyquist_khz: float,
        cutoff_khz: float = 0.0,
        status: AnalysisStatus = AnalysisStatus.GENUINE,
        max_khz: float | None = None,
    ):
        self._last_sxx_db = normalized_db
        self._last_freqs_khz = frequencies_khz
        self._last_times = times

        self._remove_colorbar()
        self.ax.clear()
        self.ax.set_facecolor("#0D0F13")

        mesh = self.ax.pcolormesh(
            times,
            frequencies_khz,
            normalized_db,
            shading="auto",
            cmap=PALETTE_MAP.get(self.palette, "inferno"),
            vmin=-96.0,
            vmax=0.0,
            rasterized=True,
        )
        y_top = min(nyquist_khz, max_khz) if max_khz else nyquist_khz
        self.ax.set_ylim(0.0, y_top)
        self.ax.set_xlim(0.0, max(1.0, float(times[-1]) if times.size else 1.0))

        if self.show_cutoff_line and 0.0 < cutoff_khz <= y_top:
            line_color = {
                AnalysisStatus.FAKE: "#EF4444",
                AnalysisStatus.WARNING: "#F59E0B",
                AnalysisStatus.CORRUPTED: "#A855F7",
            }.get(status, "#10B981")
            self.ax.axhline(
                y=cutoff_khz,
                color=line_color,
                linestyle="--",
                linewidth=1.4,
                alpha=0.95,
            )
            self.ax.text(
                0.985,
                min(0.95, cutoff_khz / y_top + 0.025),
                f"{cutoff_khz:.1f} kHz cutoff",
                transform=self.ax.transAxes,
                color=line_color,
                fontsize=8,
                fontfamily="monospace",
                ha="right",
                va="bottom",
                bbox={
                    "boxstyle": "round,pad=0.25",
                    "facecolor": "#121417",
                    "edgecolor": line_color,
                    "alpha": 0.88,
                },
            )

        self.ax.set_ylabel(
            "kHz", color="#9CA3AF", fontsize=8, fontfamily="monospace", labelpad=6
        )
        self.ax.set_xlabel(
            "Time (s)", color="#9CA3AF", fontsize=8, fontfamily="monospace", labelpad=4
        )
        self.ax.tick_params(colors="#9CA3AF", labelsize=7.5)
        for spine in self.ax.spines.values():
            spine.set_color("#2A2F3A")
        self.ax.grid(color="#FFFFFF", alpha=0.06, linewidth=0.6)

        self._cbar = self.fig.colorbar(mesh, ax=self.ax, pad=0.02, aspect=26)
        self._cbar.set_ticks([0, -48, -96])
        self._cbar.set_ticklabels(["0 dB", "-48", "-96"])
        self._cbar.ax.tick_params(colors="#9CA3AF", labelsize=7)
        self._cbar.outline.set_edgecolor("#2A2F3A")

        # Generous left & bottom margins so vertical 'kHz' and 'Time (s)' never clip
        self.fig.subplots_adjust(left=0.15, right=0.94, top=0.94, bottom=0.16)
        self.draw_idle()


    def get_peak_energy_time_sec(self) -> float | None:
        """Return timestamp (seconds) of maximum average spectral energy."""
        if self._last_sxx_db is None or self._last_times is None or self._last_times.size == 0:
            return None
        energy_per_frame = np.mean(self._last_sxx_db, axis=0)
        peak_idx = int(np.argmax(energy_per_frame))
        peak_idx = min(max(peak_idx, 0), self._last_times.size - 1)
        return float(self._last_times[peak_idx])

    def _on_mouse_move(self, event):
        if event.inaxes != self.ax or self._last_sxx_db is None:
            return
        if event.xdata is None or event.ydata is None:
            return

        time_idx = int(np.searchsorted(self._last_times, float(event.xdata)))
        freq_idx = int(np.searchsorted(self._last_freqs_khz, float(event.ydata)))
        time_idx = min(max(time_idx, 0), self._last_sxx_db.shape[1] - 1)
        freq_idx = min(max(freq_idx, 0), self._last_sxx_db.shape[0] - 1)
        db_level = float(self._last_sxx_db[freq_idx, time_idx])
        self.hovered.emit(float(event.ydata), float(event.xdata), db_level)
