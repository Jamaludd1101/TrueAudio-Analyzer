"""
True full-duration streaming audio analyzer.
Processes every PCM frame from start to finish in constant RAM using
SoundFile block streaming or a chunked FFmpeg float32le stdout pipe.
"""

from __future__ import annotations

import gc
import math
import shutil
import os
import subprocess

from utils.paths import get_ffmpeg_executable
import threading
import traceback
from collections.abc import Generator
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path

import numpy as np
import soundfile as sf
from mutagen import File as MutagenFile
from scipy import signal

SUPPORTED_EXTENSIONS = {".flac", ".wav", ".mp3", ".aiff", ".aif", ".m4a", ".alac"}
DEFAULT_BLOCKSIZE = 65536
PEAK_OVERLAP_SAMPLES = 32

_SUBTYPE_BIT_DEPTH = {
    "PCM_S8": 8,
    "PCM_U8": 8,
    "PCM_16": 16,
    "PCM_24": 24,
    "PCM_32": 32,
    "FLOAT": 32,
    "DOUBLE": 64,
}


class AnalysisStatus(str, Enum):
    PENDING = "PENDING"
    SCANNING = "SCANNING"
    FAKE = "FAKE"
    GENUINE = "GENUINE"
    WARNING = "WARNING"
    CORRUPTED = "CORRUPTED"


@dataclass
class AnalysisConfig:
    """Engine settings synchronized with the desktop settings modal."""

    strictness: str = "Standard"
    min_cutoff_khz: float = 20.5
    detect_upsampled_hires: bool = True
    fft_size: int = 4096


@dataclass
class AudioAnalysisResult:
    """Complete result record for a single audio track."""

    file_path: str
    file_name: str
    fmt: str
    status: AnalysisStatus
    claimed_bitrate_kbps: int = 0
    detected_bitrate_kbps: int = 0
    freq_cutoff_khz: float = 0.0
    sample_rate_hz: int = 0
    channels: int = 0
    duration_sec: float = 0.0
    file_size_mb: float = 0.0
    bit_depth: int = 0
    dynamic_range_dr: str = "-"
    true_peak_dbfs: str = "-"
    verdict_note: str = ""
    error_code: str = ""
    error_log: str = ""
    analyzed_at: str = field(
        default_factory=lambda: datetime.now().strftime("%H:%M:%S")
    )


def _format_log_line(level: str, message: str) -> str:
    timestamp = datetime.now().strftime("%H:%M:%S")
    return f"[{timestamp}] {level:<5} {message}"


def _extract_metadata(path: Path) -> dict:
    """Read container/codec metadata via Mutagen with SoundFile bit-depth fallback."""
    metadata = {
        "fmt": path.suffix.lstrip(".").upper() or "UNK",
        "claimed_br": 0,
        "sample_rate": 0,
        "channels": 0,
        "duration": 0.0,
        "bit_depth": 0,
    }
    try:
        audio = MutagenFile(str(path))
        if audio is not None and audio.info is not None:
            info = audio.info
            metadata["claimed_br"] = (
                int(round(info.bitrate / 1000.0))
                if getattr(info, "bitrate", None)
                else 0
            )
            metadata["sample_rate"] = (
                int(info.sample_rate) if getattr(info, "sample_rate", None) else 0
            )
            metadata["channels"] = (
                int(info.channels) if getattr(info, "channels", None) else 0
            )
            metadata["duration"] = (
                float(info.length) if getattr(info, "length", None) else 0.0
            )
            bps = getattr(info, "bits_per_sample", None)
            if bps:
                metadata["bit_depth"] = int(bps)
    except Exception:
        pass

    # Fallback to SoundFile header info for WAV/AIFF/FLAC if bit_depth or stream fields are missing
    if (
        metadata["bit_depth"] == 0
        or metadata["sample_rate"] == 0
        or metadata["channels"] == 0
    ):
        try:
            sf_info = sf.info(str(path))
            if metadata["sample_rate"] == 0:
                metadata["sample_rate"] = int(sf_info.samplerate)
            if metadata["channels"] == 0:
                metadata["channels"] = int(sf_info.channels)
            if metadata["duration"] <= 0.0:
                metadata["duration"] = float(sf_info.duration)
            if metadata["bit_depth"] == 0:
                metadata["bit_depth"] = _SUBTYPE_BIT_DEPTH.get(
                    str(sf_info.subtype).upper(), 0
                )
        except Exception:
            pass

    if metadata["bit_depth"] == 0 and metadata["fmt"] in {
        "FLAC",
        "WAV",
        "AIFF",
        "AIF",
        "ALAC",
    }:
        metadata["bit_depth"] = 16

    return metadata


def _probe_stream_with_ffprobe(path: Path) -> tuple[int, int, float]:
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return 0, 0, 0.0

    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=sample_rate,channels,duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    try:
        extra = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, **extra)
        if proc.returncode != 0:
            return 0, 0, 0.0
        lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        sr = int(lines[0]) if len(lines) >= 1 and lines[0].isdigit() else 0
        ch = int(lines[1]) if len(lines) >= 2 and lines[1].isdigit() else 0
        dur = 0.0
        if len(lines) >= 3:
            try:
                dur = float(lines[2])
            except ValueError:
                dur = 0.0
        return sr, ch, dur
    except Exception:
        return 0, 0, 0.0


def _iter_ffmpeg_chunks(
    path: Path,
    blocksize: int = DEFAULT_BLOCKSIZE,
    sample_rate: int = 0,
    channels: int = 0,
    cancel_event: threading.Event | None = None,
) -> Generator[tuple[np.ndarray, int, int], None, None]:
    candidate = get_ffmpeg_executable()
    ffmpeg_bin = candidate if Path(candidate).exists() else shutil.which(candidate)
    if not ffmpeg_bin:
        raise RuntimeError(
            "FFmpeg was not found in PATH; install FFmpeg to decode M4A/MP3/ALAC files."
        )

    if sample_rate <= 0 or channels <= 0:
        p_sr, p_ch, _ = _probe_stream_with_ffprobe(path)
        sample_rate = sample_rate or p_sr or 44100
        channels = channels or p_ch or 2

    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-vn",
        "-ac",
        str(channels),
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "pipe:1",
    ]
    bytes_per_frame = channels * 4
    chunk_bytes = blocksize * bytes_per_frame

    popen_kwargs = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=chunk_bytes,
        **popen_kwargs,
    )
    remainder = b""
    yielded_any = False

    try:
        assert proc.stdout is not None
        while True:
            if cancel_event is not None and cancel_event.is_set():
                proc.kill()
                break

            raw = proc.stdout.read(chunk_bytes)
            if not raw:
                break

            buf = remainder + raw
            usable = (len(buf) // bytes_per_frame) * bytes_per_frame
            remainder = buf[usable:]
            if usable == 0:
                continue

            chunk = np.frombuffer(buf[:usable], dtype=np.float32).reshape(-1, channels)
            yielded_any = True
            yield chunk, sample_rate, channels

        if remainder and len(remainder) >= bytes_per_frame:
            usable = (len(remainder) // bytes_per_frame) * bytes_per_frame
            chunk = np.frombuffer(remainder[:usable], dtype=np.float32).reshape(
                -1, channels
            )
            yielded_any = True
            yield chunk, sample_rate, channels

        stderr_data = b""
        if proc.stderr is not None:
            stderr_data = proc.stderr.read()
        ret = proc.wait(timeout=15)

        if not (cancel_event and cancel_event.is_set()):
            if ret != 0:
                msg = stderr_data.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"FFmpeg decode failed: {msg or 'Unknown error'}")
            if not yielded_any:
                raise ValueError("FFmpeg decoded zero PCM frames.")
    finally:
        if proc.poll() is None:
            proc.kill()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        if proc.stdout:
            proc.stdout.close()
        if proc.stderr:
            proc.stderr.close()


def iter_audio_chunks(
    path: Path,
    blocksize: int = DEFAULT_BLOCKSIZE,
    known_sample_rate: int = 0,
    known_channels: int = 0,
    cancel_event: threading.Event | None = None,
) -> Generator[tuple[np.ndarray, int, int], None, None]:
    native_exts = {".flac", ".wav", ".aiff", ".aif"}
    if path.suffix.lower() in native_exts:
        try:
            with sf.SoundFile(str(path), mode="r") as source:
                sr = int(source.samplerate)
                ch = int(source.channels)
                if len(source) <= 0:
                    raise ValueError("Audio file contains zero readable PCM frames.")
                for block in source.blocks(
                    blocksize=blocksize,
                    dtype="float32",
                    always_2d=True,
                ):
                    if cancel_event is not None and cancel_event.is_set():
                        return
                    if block.size == 0:
                        continue
                    yield block, sr, ch
            return
        except Exception:
            pass

    yield from _iter_ffmpeg_chunks(
        path=path,
        blocksize=blocksize,
        sample_rate=known_sample_rate,
        channels=known_channels,
        cancel_event=cancel_event,
    )


class _StreamingMetricsAccumulator:
    def __init__(self, sample_rate: int, channels: int, fft_size: int = 4096):
        self.sample_rate = max(1, int(sample_rate))
        self.channels = max(1, int(channels))
        self.fft_size = max(256, int(fft_size))
        self.hop_size = self.fft_size // 2
        self.total_frames = 0

        self.global_true_peak = 0.0
        self._peak_overlap: np.ndarray | None = None

        self.dr_block_size = self.sample_rate * 3
        self._dr_sum_sq = np.zeros(self.channels, dtype=np.float64)
        self._dr_filled = 0
        self.dr_block_rms: list[np.ndarray] = []
        self._total_sum_sq = np.zeros(self.channels, dtype=np.float64)

        self._window = np.hanning(self.fft_size).astype(np.float32)
        self._win_power = float(np.sum(self._window.astype(np.float64) ** 2))
        self._psd_sum = np.zeros(self.fft_size // 2 + 1, dtype=np.float64)
        self._psd_count = 0
        self._fft_carry = np.empty(0, dtype=np.float32)

    def update(self, chunk: np.ndarray) -> None:
        frames = chunk.shape[0]
        if frames == 0:
            return
        self.total_frames += frames
        self._update_true_peak(chunk)
        self._update_dr(chunk)
        mono = np.mean(chunk, axis=1, dtype=np.float32)
        self._update_psd(mono)
        del mono

    def _update_true_peak(self, chunk: np.ndarray) -> None:
        seg = (
            np.concatenate((self._peak_overlap, chunk), axis=0)
            if self._peak_overlap is not None
            else chunk
        )
        sample_max = float(np.max(np.abs(seg)))
        if sample_max > self.global_true_peak * 0.7:
            try:
                oversampled = signal.resample_poly(seg, up=4, down=1, axis=0)
                chunk_peak = float(np.max(np.abs(oversampled)))
                del oversampled
            except Exception:
                chunk_peak = sample_max
        else:
            chunk_peak = sample_max

        self.global_true_peak = max(self.global_true_peak, chunk_peak)

        tail_len = min(PEAK_OVERLAP_SAMPLES, chunk.shape[0])
        self._peak_overlap = chunk[-tail_len:].copy()
        if seg is not chunk:
            del seg

    def _update_dr(self, chunk: np.ndarray) -> None:
        self._total_sum_sq += np.sum(chunk.astype(np.float64) ** 2, axis=0)
        pos = 0
        total = chunk.shape[0]
        while pos < total:
            need = self.dr_block_size - self._dr_filled
            take = min(need, total - pos)
            part = chunk[pos : pos + take]
            self._dr_sum_sq += np.sum(part.astype(np.float64) ** 2, axis=0)
            self._dr_filled += take
            pos += take

            if self._dr_filled == self.dr_block_size:
                rms = np.sqrt(self._dr_sum_sq / self.dr_block_size + 1e-12)
                self.dr_block_rms.append(rms)
                self._dr_sum_sq.fill(0.0)
                self._dr_filled = 0

    def _update_psd(self, mono: np.ndarray) -> None:
        buf = (
            np.concatenate((self._fft_carry, mono))
            if self._fft_carry.size > 0
            else mono
        )
        n = buf.shape[0]
        nfft = self.fft_size
        hop = self.hop_size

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
                sub = frames[start : start + batch] * self._window
                spec = np.fft.rfft(sub, axis=1)
                power = (
                    spec.real.astype(np.float64) ** 2
                    + spec.imag.astype(np.float64) ** 2
                )
                self._psd_sum += np.sum(power, axis=0)
                self._psd_count += sub.shape[0]
                del sub, spec, power

            self._fft_carry = buf[num_frames * hop :].copy()
        else:
            self._fft_carry = buf.copy()

        if buf is not mono:
            del buf

    def finalize_true_peak_dbfs(self) -> float:
        if self.global_true_peak <= 1e-12:
            return -96.0
        return 20.0 * math.log10(self.global_true_peak)

    def finalize_dynamic_range(self) -> int:
        if self._dr_filled > 0:
            tail_rms = np.sqrt(self._dr_sum_sq / self._dr_filled + 1e-12)
            self.dr_block_rms.append(tail_rms)
            self._dr_filled = 0

        if not self.dr_block_rms:
            if self.total_frames == 0:
                return 0
            rms = np.sqrt(self._total_sum_sq / self.total_frames + 1e-12)
            overall_rms = float(np.mean(rms))
            if overall_rms <= 1e-9 or self.global_true_peak <= 1e-9:
                return 0
            return max(
                0, int(round(20.0 * math.log10(self.global_true_peak / overall_rms)))
            )

        rms_mat = np.vstack(self.dr_block_rms)
        num_blocks = rms_mat.shape[0]
        top_count = max(1, int(math.ceil(num_blocks * 0.2)))

        channel_drs: list[float] = []
        for ch in range(self.channels):
            rms_sorted = np.sort(rms_mat[:, ch])[::-1]
            top_rms = float(np.mean(rms_sorted[:top_count]))
            overall_rms = float(
                np.sqrt(self._total_sum_sq[ch] / max(1, self.total_frames) + 1e-12)
            )
            if top_rms > 1e-9 and overall_rms > 1e-9:
                channel_drs.append(20.0 * math.log10(top_rms / overall_rms))

        return 0 if not channel_drs else max(0, int(round(float(np.mean(channel_drs)))))

    def finalize_cutoff_khz(self, strictness: str = "Standard") -> float:
        if self._psd_count == 0:
            if self._fft_carry.size < 256:
                return 0.0
            n = 2 ** int(math.floor(math.log2(self._fft_carry.size)))
            win = np.hanning(n).astype(np.float32)
            spec = np.fft.rfft(self._fft_carry[:n] * win)
            psd = spec.real.astype(np.float64) ** 2 + spec.imag.astype(np.float64) ** 2
            freqs = np.fft.rfftfreq(n, d=1.0 / self.sample_rate)
        else:
            psd = self._psd_sum / (self._psd_count * max(self._win_power, 1e-12))
            freqs = np.fft.rfftfreq(self.fft_size, d=1.0 / self.sample_rate)

        psd_db = 10.0 * np.log10(np.maximum(psd, 1e-15))
        psd_smooth = signal.savgol_filter(psd_db, 15, 2) if len(psd_db) > 15 else psd_db

        mid_mask = (freqs >= 1000.0) & (freqs <= min(8000.0, self.sample_rate * 0.4))
        if not np.any(mid_mask):
            return round((self.sample_rate / 2.0) / 1000.0, 2)

        reference_db = float(np.percentile(psd_smooth[mid_mask], 85))
        if strictness == "Strict Audiophile":
            drop_db = 48.0
        elif strictness == "Lenient":
            drop_db = 62.0
        else:
            drop_db = 54.0

        active_indices = np.where(psd_smooth >= reference_db - drop_db)[0]
        if active_indices.size == 0:
            return 0.0
        cutoff_hz = float(freqs[active_indices[-1]])
        return round(min(cutoff_hz, self.sample_rate / 2.0) / 1000.0, 2)


def _infer_detected_bitrate(
    fmt: str,
    cutoff_khz: float,
    claimed_br: int,
    sample_rate: int,
) -> int:
    if fmt in {"MP3", "M4A"} and claimed_br <= 320 and cutoff_khz >= 19.0:
        return claimed_br
    if cutoff_khz < 15.2:
        return 96
    if cutoff_khz < 16.8:
        return 128
    if cutoff_khz < 17.8:
        return 160
    if cutoff_khz < 18.8:
        return 192
    if cutoff_khz < 19.8:
        return 256
    if cutoff_khz < 20.5:
        return 320
    if sample_rate > 48000 and cutoff_khz > 24.0:
        return claimed_br or 2400
    return claimed_br or 1024


def analyze_audio_file(
    file_path: str,
    config: AnalysisConfig | None = None,
    cancel_event: threading.Event | None = None,
) -> AudioAnalysisResult:
    cfg = config or AnalysisConfig()
    path = Path(file_path)
    logs = [_format_log_line("INFO", f"Opening full-duration stream: {path.name}")]

    if not path.exists():
        logs.append(_format_log_line("ERROR", "File does not exist on disk."))
        return AudioAnalysisResult(
            file_path=str(path),
            file_name=path.name,
            fmt=path.suffix.lstrip(".").upper() or "UNK",
            status=AnalysisStatus.CORRUPTED,
            error_code="ERR_FILE_NOT_FOUND",
            error_log="\n".join(logs),
            verdict_note="File could not be found at the specified path.",
        )

    size_mb = path.stat().st_size / (1024.0 * 1024.0)
    accumulator: _StreamingMetricsAccumulator | None = None
    try:
        metadata = _extract_metadata(path)
        sample_rate = metadata["sample_rate"]
        channels = metadata["channels"]

        for chunk, chunk_sr, chunk_ch in iter_audio_chunks(
            path,
            blocksize=DEFAULT_BLOCKSIZE,
            known_sample_rate=sample_rate,
            known_channels=channels,
            cancel_event=cancel_event,
        ):
            if cancel_event is not None and cancel_event.is_set():
                return AudioAnalysisResult(
                    file_path=str(path),
                    file_name=path.name,
                    fmt=metadata["fmt"],
                    status=AnalysisStatus.PENDING,
                    file_size_mb=round(size_mb, 2),
                    bit_depth=metadata["bit_depth"],
                    verdict_note="Scan cancelled.",
                )

            if accumulator is None:
                sample_rate = chunk_sr
                channels = chunk_ch
                accumulator = _StreamingMetricsAccumulator(
                    sample_rate=sample_rate,
                    channels=channels,
                    fft_size=cfg.fft_size,
                )

            accumulator.update(chunk)
            del chunk

        if accumulator is None or accumulator.total_frames == 0:
            raise ValueError("Audio file contains zero readable PCM frames.")

        duration_sec = metadata["duration"] or (
            accumulator.total_frames / float(sample_rate)
        )
        cutoff_khz = accumulator.finalize_cutoff_khz(strictness=cfg.strictness)
        true_peak_db = accumulator.finalize_true_peak_dbfs()
        dynamic_range = accumulator.finalize_dynamic_range()
        detected_bitrate = _infer_detected_bitrate(
            metadata["fmt"], cutoff_khz, metadata["claimed_br"], sample_rate
        )

        lossless_container = metadata["fmt"] in {"FLAC", "WAV", "AIFF", "AIF", "ALAC"}
        high_resolution = sample_rate >= 48000
        minimum_cutoff = cfg.min_cutoff_khz
        if cfg.strictness == "Strict Audiophile":
            minimum_cutoff = max(minimum_cutoff, 21.0)
        elif cfg.strictness == "Lenient":
            minimum_cutoff = min(minimum_cutoff, 19.5)

        if lossless_container and cutoff_khz < 18.8:
            status = AnalysisStatus.FAKE
            verdict = (
                f"Sharp spectral cutoff at {cutoff_khz:.1f} kHz indicates likely lossy "
                f"transcode (~{detected_bitrate} kbps) wrapped inside {metadata['fmt']}."
            )
        elif (
            lossless_container
            and cfg.detect_upsampled_hires
            and high_resolution
            and cutoff_khz <= 22.3
        ):
            status = AnalysisStatus.WARNING
            verdict = (
                f"Sample rate is {sample_rate / 1000:.1f} kHz, but energy rolls off near "
                f"{cutoff_khz:.1f} kHz (possible upsampled CD-quality source)."
            )
        elif lossless_container and cutoff_khz < minimum_cutoff:
            status = AnalysisStatus.WARNING
            verdict = (
                f"Frequency cutoff ({cutoff_khz:.1f} kHz) sits below the configured "
                f"threshold ({minimum_cutoff:.1f} kHz)."
            )
        elif not lossless_container and cutoff_khz < 18.5:
            status = AnalysisStatus.WARNING
            verdict = f"Lossy container with noticeable low-pass filter at {cutoff_khz:.1f} kHz."
        else:
            status = AnalysisStatus.GENUINE
            verdict = (
                "Verified native Hi-Res spectrum with full ultrasonic content."
                if high_resolution and cutoff_khz > 24.0
                else "No signs of lossy transcoding detected."
            )

        bit_depth = metadata["bit_depth"]
        logs.append(
            _format_log_line(
                "INFO",
                f"Full-track scan complete ({accumulator.total_frames:,} frames): "
                f"{status.value} ({cutoff_khz:.1f} kHz, {bit_depth}-bit)",
            )
        )
        return AudioAnalysisResult(
            file_path=str(path),
            file_name=path.name,
            fmt=metadata["fmt"],
            status=status,
            claimed_bitrate_kbps=metadata["claimed_br"]
            or int(sample_rate * channels * (bit_depth or 16) / 1000),
            detected_bitrate_kbps=detected_bitrate,
            freq_cutoff_khz=round(cutoff_khz, 1),
            sample_rate_hz=sample_rate,
            channels=channels,
            duration_sec=duration_sec,
            file_size_mb=round(size_mb, 2),
            bit_depth=bit_depth,
            dynamic_range_dr=f"DR{dynamic_range}" if dynamic_range > 0 else "-",
            true_peak_dbfs=(
                f"{true_peak_db:+.1f} dBFS"
                if true_peak_db > -95.0
                else "-infinity dBFS"
            ),
            verdict_note=verdict,
            error_log="\n".join(logs),
        )
    except Exception as exc:
        logs.append(_format_log_line("ERROR", f"{type(exc).__name__}: {exc}"))
        logs.append(
            _format_log_line(
                "FAIL", "Spectral FFT aborted: stream is unreadable or corrupted."
            )
        )
        logs.append(traceback.format_exc(limit=3).strip())
        return AudioAnalysisResult(
            file_path=str(path),
            file_name=path.name,
            fmt=path.suffix.lstrip(".").upper() or "UNK",
            status=AnalysisStatus.CORRUPTED,
            file_size_mb=round(size_mb, 2),
            verdict_note=f"Failed to decode audio stream: {exc}",
            error_code="ERR_DECODE_FAILURE",
            error_log="\n".join(logs),
        )
    finally:
        if accumulator is not None:
            del accumulator
        gc.collect()
