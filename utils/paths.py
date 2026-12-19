from __future__ import annotations

import os
import sys
from pathlib import Path


def get_base_dir() -> Path:
    """Mengembalikan root direktori proyek saat dev atau folder internal saat .exe."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent.parent


def get_resource_path(relative_path: str) -> str:
    """Mengambil path absolut untuk assets, ikon, dll."""
    return str(get_base_dir() / relative_path)


def get_ffmpeg_executable() -> str:
    """Mencari ffmpeg.exe bawaan di folder bin/, fallback ke PATH sistem."""
    bundled_ffmpeg = get_base_dir() / "bin" / "ffmpeg.exe"
    if bundled_ffmpeg.exists():
        return str(bundled_ffmpeg)
    return "ffmpeg"
