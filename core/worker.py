"""
Bounded producer-consumer batch scanner powered by QThreadPool and QRunnable.
Prevents thread/signal flooding on 100-1,000+ file batches with strict backpressure,
per-batch cancellation tokens, and fault isolation.
"""

from __future__ import annotations

import os
import threading
import traceback
from collections import deque
from collections.abc import Iterable
from pathlib import Path

from PyQt6.QtCore import QObject, QRunnable, QThreadPool, pyqtSignal, pyqtSlot

from core.analyzer import (
    AnalysisConfig,
    AnalysisStatus,
    AudioAnalysisResult,
    analyze_audio_file,
)


def _default_max_workers() -> int:
    return min(4, max(2, os.cpu_count() or 2))


class WorkerSignals(QObject):
    finished = pyqtSignal(
        int, str, object
    )  # (batch_id, file_path, AudioAnalysisResult)


class AnalyzeTask(QRunnable):
    """Single-file audio analysis task with strict fault isolation."""

    def __init__(
        self,
        batch_id: int,
        file_path: str,
        config: AnalysisConfig,
        cancel_event: threading.Event,
    ):
        super().__init__()
        self.setAutoDelete(True)
        self.batch_id = batch_id
        self.file_path = file_path
        self.config = config
        self.cancel_event = cancel_event
        self.signals = WorkerSignals()

    @pyqtSlot()
    def run(self):
        if self.cancel_event.is_set():
            self.signals.finished.emit(self.batch_id, self.file_path, None)
            return

        result: AudioAnalysisResult | None = None
        try:
            result = analyze_audio_file(
                self.file_path,
                self.config,
                cancel_event=self.cancel_event,
            )
        except BaseException as exc:  # noqa: BLE001 - strict worker fault isolation
            path = Path(self.file_path)
            err_trace = traceback.format_exc(limit=3).strip()
            result = AudioAnalysisResult(
                file_path=self.file_path,
                file_name=path.name,
                fmt=path.suffix.lstrip(".").upper() or "UNK",
                status=AnalysisStatus.CORRUPTED,
                error_code="ERR_WORKER_CRASH",
                verdict_note=f"Worker isolated fatal error: {type(exc).__name__}: {exc}",
                error_log=f"{type(exc).__name__}: {exc}\n{err_trace}",
            )
        finally:
            if self.cancel_event.is_set():
                self.signals.finished.emit(self.batch_id, self.file_path, None)
            else:
                self.signals.finished.emit(self.batch_id, self.file_path, result)


class BatchScanManager(QObject):
    """
    Sliding-window batch manager that keeps at most `max_workers` tasks in-flight.
    Submits the next file only when a running worker finishes.
    """

    progress = pyqtSignal(int, int, str)
    result_ready = pyqtSignal(object)
    batch_finished = pyqtSignal(bool)

    def __init__(self, max_threads: int | None = None, parent=None):
        super().__init__(parent)
        self.pool = QThreadPool.globalInstance()
        self._max_workers = self._clamp_workers(max_threads or _default_max_workers())
        self.pool.setMaxThreadCount(self._max_workers)

        self._lock = threading.Lock()
        self._pending: deque[str] = deque()
        self._cancel_event: threading.Event = threading.Event()
        self._batch_id = 0
        self._active_workers = 0
        self._total = 0
        self._done = 0
        self._active = False
        self._current_config: AnalysisConfig | None = None

    @staticmethod
    def _clamp_workers(count: int) -> int:
        cap = min(4, max(2, os.cpu_count() or 2))
        return max(1, min(cap, int(count)))

    def set_max_threads(self, count: int):
        self._max_workers = self._clamp_workers(count)
        self.pool.setMaxThreadCount(self._max_workers)

    @property
    def is_scanning(self) -> bool:
        with self._lock:
            return self._active

    def start_batch(self, file_paths: Iterable[str], config: AnalysisConfig):
        paths = list(file_paths)
        if not paths:
            self.batch_finished.emit(False)
            return

        with self._lock:
            if self._active:
                raise RuntimeError("A batch scan is already in progress.")

            self._batch_id += 1
            batch_id = self._batch_id
            # Fresh token per batch so old cancelling threads can never affect new scans
            cancel_event = threading.Event()
            self._cancel_event = cancel_event
            self._pending = deque(paths)
            self._total = len(paths)
            self._done = 0
            # Preserve active_workers from cancelled old tasks; they still occupy
            # physical pool slots until their stale callbacks arrive.
            self._active = True
            self._current_config = config

        self._fill_window(batch_id, cancel_event, config)

    def cancel(self):
        with self._lock:
            if not self._active:
                return
            self._cancel_event.set()
            self._pending.clear()
            self._active = False
        self.batch_finished.emit(True)

    def _fill_window(
        self,
        batch_id: int,
        cancel_event: threading.Event,
        config: AnalysisConfig,
    ):
        to_start: list[str] = []
        with self._lock:
            if not self._active or batch_id != self._batch_id or cancel_event.is_set():
                return
            while self._pending and self._active_workers < self._max_workers:
                to_start.append(self._pending.popleft())
                self._active_workers += 1

        for path in to_start:
            task = AnalyzeTask(batch_id, path, config, cancel_event)
            task.signals.finished.connect(self._handle_task_finished)
            self.pool.start(task)

    @pyqtSlot(int, str, object)
    def _handle_task_finished(
        self,
        batch_id: int,
        file_path: str,
        result: AudioAnalysisResult | None,
    ):
        stale_batch = False
        fill_batch: tuple[int, threading.Event, AnalysisConfig] | None = None
        emit_result = False
        emit_finished = False
        done = 0
        total = 0
        current_name = os.path.basename(file_path)
        config: AnalysisConfig | None = None
        cancel_event: threading.Event | None = None

        with self._lock:
            # Drop stale signals from previous/cancelled batches
            if batch_id != self._batch_id:
                stale_batch = True
                self._active_workers = max(0, self._active_workers - 1)
                if self._active and self._current_config is not None:
                    fill_batch = (
                        self._batch_id,
                        self._cancel_event,
                        self._current_config,
                    )
            else:
                self._active_workers = max(0, self._active_workers - 1)
                if not self._active or self._cancel_event.is_set():
                    pass
                else:
                    self._done += 1
                    done = self._done
                    total = self._total
                    config = self._current_config
                    cancel_event = self._cancel_event

                    if result is not None:
                        emit_result = True
                        current_name = result.file_name

                    if done >= total or (not self._pending and self._active_workers == 0):
                        self._active = False
                        emit_finished = True

        if stale_batch and fill_batch is not None:
            new_batch_id, new_cancel_event, new_config = fill_batch
            self._fill_window(new_batch_id, new_cancel_event, new_config)
        if stale_batch:
            return

        if not emit_result and not emit_finished and config is None:
            return

        if emit_result and result is not None:
            self.result_ready.emit(result)

        self.progress.emit(done, total, current_name)

        if emit_finished:
            self.batch_finished.emit(False)
        elif config is not None and cancel_event is not None:
            self._fill_window(batch_id, cancel_event, config)
