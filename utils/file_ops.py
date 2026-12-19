from __future__ import annotations

import csv
import json
import os
import shutil
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from html import escape
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

STATUS_FOLDER_NAMES = {
    "GENUINE": "Genuine",
    "FAKE": "Fake",
    "WARNING": "Warning",
    "CORRUPTED": "Corrupted",
    "PENDING": "Pending",
    "SCANNING": "Pending",
}


def _unique_destination(directory: Path, filename: str) -> Path:
    destination = directory / filename
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    counter = 1
    while destination.exists():
        destination = directory / f"{stem}_{counter}{suffix}"
        counter += 1
    return destination


def safe_quarantine_move(source: str, quarantine_dir: str) -> str:
    """Move a file safely, preserving it under a unique filename if needed."""
    source_path = Path(source)
    if not source_path.exists():
        raise FileNotFoundError(source)

    destination_dir = Path(quarantine_dir).expanduser()
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = _unique_destination(destination_dir, source_path.name)
    return str(shutil.move(str(source_path), str(destination)))


def tag_fake_filename(source: str) -> str:
    """Add [FAKE] to a source filename, without overwriting an existing file."""
    source_path = Path(source)
    if not source_path.exists():
        raise FileNotFoundError(source)
    if source_path.stem.upper().startswith("[FAKE]"):
        return str(source_path)

    destination = _unique_destination(source_path.parent, f"[FAKE] {source_path.name}")
    source_path.rename(destination)
    return str(destination)


def organize_by_status(
    sources: Iterable[str],
    base_dir: str,
    status_by_path: Mapping[str, str],
    tag_fake: bool = True,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """
    Move each source file into `<base_dir>/<StatusFolder>/`.
    Returns `(moved_pairs, errors)` where `moved_pairs` is list of `(old_path, new_path)`.
    """
    root = Path(base_dir).expanduser()
    moved: list[tuple[str, str]] = []
    errors: list[tuple[str, str]] = []

    for src in sources:
        src_path = Path(src)
        if not src_path.exists():
            errors.append((src, "File not found"))
            continue

        try:
            raw_status = str(
                status_by_path.get(str(src_path.resolve()), "PENDING")
            ).upper()
            folder_name = STATUS_FOLDER_NAMES.get(raw_status, "Pending")
            dest_dir = root / folder_name
            dest_dir.mkdir(parents=True, exist_ok=True)

            target_name = src_path.name
            if (
                tag_fake
                and raw_status == "FAKE"
                and not src_path.stem.upper().startswith("[FAKE]")
            ):
                target_name = f"[FAKE] {src_path.name}"

            dest_path = _unique_destination(dest_dir, target_name)
            shutil.move(str(src_path), str(dest_path))
            moved.append((src, str(dest_path)))
        except Exception as exc:
            errors.append((src, str(exc)))

    return moved, errors


def move_to_recycle_bin(
    sources: Iterable[str],
) -> tuple[list[str], list[tuple[str, str]]]:
    """
    Safely move files to the OS Recycle Bin / Trash via send2trash.
    Returns `(trashed_paths, errors)`.
    """
    try:
        from send2trash import send2trash
    except ImportError as exc:
        raise RuntimeError(
            "send2trash is not installed. Run: pip install send2trash>=1.8.2"
        ) from exc

    trashed: list[str] = []
    errors: list[tuple[str, str]] = []
    for src in sources:
        path = Path(src)
        if not path.exists():
            errors.append((src, "File not found"))
            continue
        try:
            send2trash(str(path))
            trashed.append(src)
        except Exception as exc:
            errors.append((src, str(exc)))
    return trashed, errors


def delete_permanently(
    sources: Iterable[str],
) -> tuple[list[str], list[tuple[str, str]]]:
    """
    Permanently erase files from disk (bypasses Recycle Bin).
    Returns `(deleted_paths, errors)`.
    """
    deleted: list[str] = []
    errors: list[tuple[str, str]] = []
    for src in sources:
        path = Path(src)
        if not path.exists():
            errors.append((src, "File not found"))
            continue
        try:
            os.remove(path)
            deleted.append(src)
        except Exception as exc:
            errors.append((src, str(exc)))
    return deleted, errors


def write_backup_manifest(source_files: Iterable[str], manifest_path: str) -> str:
    """Write a JSON manifest containing source paths and their SHA-256 digest."""
    import hashlib

    records = []
    for source in source_files:
        path = Path(source)
        record = {
            "original_path": str(path),
            "exists": path.exists(),
            "size_bytes": path.stat().st_size if path.exists() else 0,
        }
        if path.exists():
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            record["sha256"] = digest.hexdigest()
        records.append(record)

    target = Path(manifest_path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(
            {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "files": records,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return str(target)


def _result_rows(results: Sequence) -> list[list]:
    rows = []
    for result in results:
        rows.append(
            [
                getattr(result.status, "value", str(result.status)),
                result.file_name,
                result.fmt,
                result.claimed_bitrate_kbps,
                result.detected_bitrate_kbps,
                result.freq_cutoff_khz,
                result.sample_rate_hz,
                result.file_size_mb,
                result.dynamic_range_dr,
                result.true_peak_dbfs,
                result.verdict_note,
                result.file_path,
            ]
        )
    return rows


def export_m3u_playlist(results: Sequence, output_path: str) -> str:
    """Export tracks to an extended UTF-8 M3U8/M3U playlist."""
    target = Path(output_path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = ["#EXTM3U"]
    for result in results:
        dur = int(round(getattr(result, "duration_sec", 0.0) or 0.0))
        status = getattr(result.status, "value", str(result.status))
        lines.append(f"#EXTINF:{dur},[{status}] {result.file_name}")
        lines.append(str(result.file_path))
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(target)


def export_report(results: Sequence, output_path: str, format_name: str) -> str:
    """Export analysis results to CSV, JSON, HTML, PDF, or M3U playlist."""
    target = Path(output_path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    export_format = format_name.lower()

    if export_format in {"m3u", "m3u8"}:
        return export_m3u_playlist(results, str(target))

    headers = [
        "Status",
        "File Name",
        "Format",
        "Claimed Bitrate",
        "Detected Bitrate",
        "Frequency Cutoff",
        "Sample Rate",
        "File Size MB",
        "Dynamic Range",
        "True Peak",
        "Verdict",
        "File Path",
    ]
    rows = _result_rows(results)

    if export_format == "csv":
        with target.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(headers)
            writer.writerows(rows)
    elif export_format == "json":
        payload = []
        for result in results:
            item = vars(result).copy()
            item["status"] = getattr(result.status, "value", str(result.status))
            payload.append(item)
        target.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    elif export_format == "html":
        table_rows = "".join(
            "<tr>"
            + "".join(f"<td>{escape(str(value))}</td>" for value in row)
            + "</tr>"
            for row in rows
        )
        table_headers = "".join(f"<th>{escape(header)}</th>" for header in headers)
        target.write_text(
            f"""<!doctype html>
<html><head><meta charset="utf-8"><title>TrueAudio Analyzer Report</title>
<style>body{{background:#121417;color:#f3f4f6;font-family:Segoe UI,sans-serif;padding:24px}}
table{{border-collapse:collapse;width:100%;font-size:12px}}th,td{{border:1px solid #2A2F3A;padding:8px}}
th{{background:#1A1D24;color:#10B981}}tr:nth-child(even){{background:#1A1D24}}</style></head>
<body><h1>TrueAudio Analyzer Report</h1><p>Generated {datetime.now().isoformat(timespec='seconds')}</p>
<table><thead><tr>{table_headers}</tr></thead><tbody>{table_rows}</tbody></table></body></html>""",
            encoding="utf-8",
        )
    elif export_format == "pdf":
        document = SimpleDocTemplate(
            str(target),
            pagesize=landscape(A4),
            leftMargin=8 * mm,
            rightMargin=8 * mm,
            topMargin=10 * mm,
            bottomMargin=10 * mm,
        )
        styles = getSampleStyleSheet()
        story = [
            Paragraph("TrueAudio Analyzer Report", styles["Title"]),
            Paragraph(datetime.now().strftime("%Y-%m-%d %H:%M:%S"), styles["Normal"]),
            Spacer(1, 4 * mm),
        ]
        pdf_headers = [
            "Status",
            "File",
            "Format",
            "Claimed",
            "Detected",
            "Cutoff",
            "SR",
            "DR",
            "Peak",
        ]
        pdf_rows = [
            [
                getattr(result.status, "value", str(result.status)),
                result.file_name,
                result.fmt,
                f"{result.claimed_bitrate_kbps} kbps",
                f"{result.detected_bitrate_kbps} kbps",
                f"{result.freq_cutoff_khz:.1f} kHz",
                f"{result.sample_rate_hz} Hz",
                result.dynamic_range_dr,
                result.true_peak_dbfs,
            ]
            for result in results
        ]
        table = Table([pdf_headers] + pdf_rows, repeatRows=1)
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1A1D24")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#2A2F3A")),
                    ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    (
                        "ROWBACKGROUNDS",
                        (0, 1),
                        (-1, -1),
                        [colors.white, colors.HexColor("#F3F4F6")],
                    ),
                ]
            )
        )
        story.append(table)
        document.build(story)
    else:
        raise ValueError(f"Unsupported export format: {format_name}")

    return str(target)
