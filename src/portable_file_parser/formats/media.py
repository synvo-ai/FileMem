from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from portable_file_parser.external import ExternalToolError, ffmpeg_convert, ffprobe
from portable_file_parser.models import Limits
from portable_file_parser.utils import json_safe, relative_path


def _gps(exif: Any) -> tuple[float | None, float | None]:
    try:
        gps = exif.get_ifd(34853)
        def decimal(values: Any, ref: str) -> float:
            degrees, minutes, seconds = (float(value) for value in values)
            result = degrees + minutes / 60 + seconds / 3600
            return -result if ref in ("S", "W") else result
        return decimal(gps[2], gps[1]), decimal(gps[4], gps[3])
    except (KeyError, TypeError, ValueError, AttributeError):
        return None, None


def _exif_metadata(exif: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        from PIL import ExifTags
    except ImportError:
        return {}, {}
    named = {ExifTags.TAGS.get(key, str(key)): json_safe(value) for key, value in exif.items()}
    gps_named: dict[str, Any] = {}
    try:
        gps_id = getattr(getattr(ExifTags, "IFD", object()), "GPSInfo", 34853)
        gps = exif.get_ifd(gps_id)
        gps_named = {ExifTags.GPSTAGS.get(key, str(key)): json_safe(value) for key, value in gps.items()}
    except (KeyError, TypeError, ValueError, AttributeError):
        pass
    return named, gps_named


def parse_image(path: Path, limits: Limits, derive_dir: Path | None = None, convert_gif: bool = False, image_handler=None) -> tuple[dict, list[str], list[dict], float | None, float | None]:
    try:
        from PIL import Image
    except ImportError:
        return {}, ["Pillow is unavailable."], [], None, None
    warnings: list[str] = []
    artifacts: list[dict] = []
    with Image.open(path) as image:
        if image.width * image.height > limits.max_image_pixels:
            raise ValueError("Image pixel count exceeds configured limit.")
        exif = image.getexif()
        latitude, longitude = _gps(exif)
        exif_named, gps_named = _exif_metadata(exif)
        frames = []
        embedded = []
        extract_frames = image_handler is not None
        is_gif = image.format == "GIF"
        loop_value = image.info.get("loop")
        start_ms = 0
        frame_count = int(getattr(image, "n_frames", 1))
        for index in range(min(frame_count, limits.max_pages)):
            image.seek(index)
            duration = image.info.get("duration")
            frame = {"index": index, "duration_ms": duration, "size": list(image.size), "mode": image.mode}
            if is_gif:
                frame.update(start_ms=start_ms, disposal=getattr(image, "disposal_method", None), extent=list(getattr(image, "dispose_extent", (0, 0, image.width, image.height))))
                if extract_frames and not getattr(image_handler, "can_extract", lambda: True)():
                    extract_frames = False
                    warnings.append("GIF frame extraction stopped at shared attachment depth/count/byte limits; timeline inspection continues.")
                if extract_frames:
                    import io
                    buffer = io.BytesIO()
                    image.convert("RGBA").save(buffer, format="PNG")
                    child = image_handler(buffer.getvalue(), f"frame-{index:06d}.png", {
                        "kind": "gif_frame", "frame_index": index, "start_ms": start_ms,
                        "duration_ms": duration, "representation": "composited_rgba_png",
                    })
                    embedded.append(child)
                    frame["attachment_path"] = child["path"]
                    if not child.get("attachment", {}).get("cache_uri"):
                        extract_frames = False
                        warnings.append("GIF frame extraction stopped after an attachment could not be cached; timeline inspection continues.")
                start_ms = start_ms + duration if start_ms is not None and duration is not None else None
            frames.append(frame)
        if frame_count > limits.max_pages:
            warnings.append("Image frames were truncated by configured limits.")
        icc_profile = image.info.get("icc_profile")
        content = {
            "format": image.format,
            "size_pixels": list(image.size),
            "pixel_count": image.width * image.height,
            "mode": image.mode,
            "frame_count": frame_count,
            "frames": frames,
            "embedded_attachments": embedded,
            "animated": bool(getattr(image, "is_animated", False)),
            "exif": {str(key): json_safe(value) for key, value in exif.items()},
            "exif_named": exif_named,
            "gps": {"latitude": latitude, "longitude": longitude, "fields": gps_named},
            "text_metadata": json_safe(getattr(image, "text", {})),
            "container_info": {key: json_safe(value) for key, value in image.info.items() if key not in {"exif", "icc_profile"}},
            "icc_profile": {
                "present": bool(icc_profile),
                "size": len(icc_profile) if isinstance(icc_profile, bytes) else 0,
                "sha256": hashlib.sha256(icc_profile).hexdigest() if isinstance(icc_profile, bytes) else None,
            },
        }
        if is_gif:
            content["timing_complete"] = len(frames) == frame_count and start_ms is not None
            content["cycle_duration_ms"] = start_ms if content["timing_complete"] else None
            content["inspected_duration_ms"] = start_ms
            content["loop"] = {
                "mode": "unspecified" if loop_value is None else "infinite" if loop_value == 0 else "finite",
                "raw_value": loop_value,
            }
    if convert_gif and path.suffix.lower() == ".gif" and derive_dir is not None:
        try:
            output = ffmpeg_convert(path, derive_dir / f"{path.stem}.mp4", ["-movflags", "+faststart", "-pix_fmt", "yuv420p"])
            artifacts.append({"kind": "gif_video", "path": relative_path(output), "tool": "ffmpeg"})
        except ExternalToolError as exc:
            warnings.append(str(exc))
    return content, warnings, artifacts, latitude, longitude


def parse_media(path: Path, derive_dir: Path | None = None, convert_video: bool = False, extract_audio: bool = False, kind: str | None = None) -> tuple[dict, list[str], list[dict]]:
    warnings: list[str] = []
    artifacts: list[dict] = []
    try:
        content = ffprobe(path)
    except ExternalToolError as exc:
        content = {"probed": False}
        warnings.append(str(exc))
    media_kind = kind or path.suffix.lower().lstrip(".")
    if derive_dir is not None and convert_video and media_kind == "mkv":
        try:
            output = ffmpeg_convert(path, derive_dir / f"{path.stem}.mp4", ["-map", "0:v?", "-map", "0:a?", "-map", "0:s?", "-c", "copy", "-c:s", "mov_text", "-movflags", "+faststart"])
            artifacts.append({"kind": "mp4", "path": relative_path(output), "method": "audio_video_stream_copy_subtitles_to_mov_text"})
        except ExternalToolError:
            try:
                output = ffmpeg_convert(path, derive_dir / f"{path.stem}.mp4", ["-map", "0:v?", "-map", "0:a?", "-map", "0:s?", "-c:v", "libx264", "-c:a", "aac", "-c:s", "mov_text", "-movflags", "+faststart"])
                artifacts.append({"kind": "mp4", "path": relative_path(output), "method": "transcode"})
                warnings.append("MKV stream copy failed; lossy H.264/AAC transcode was used.")
            except ExternalToolError as exc:
                warnings.append(str(exc))
    if derive_dir is not None and extract_audio and media_kind in ("mp4", "mkv"):
        try:
            output = ffmpeg_convert(path, derive_dir / f"{path.stem}.audio.m4a", ["-vn", "-c:a", "copy"])
            artifacts.append({"kind": "audio", "path": relative_path(output), "method": "stream_copy"})
        except ExternalToolError:
            try:
                output = ffmpeg_convert(path, derive_dir / f"{path.stem}.audio.mp3", ["-vn", "-c:a", "libmp3lame", "-q:a", "2"])
                artifacts.append({"kind": "audio", "path": relative_path(output), "method": "transcode"})
                warnings.append("Audio stream copy failed; lossy MP3 transcode was used.")
            except ExternalToolError as exc:
                warnings.append(str(exc))
    return content, warnings, artifacts


def parse_pdf(path: Path, limits: Limits, derive_dir: Path | None = None, render_pages: bool = False) -> tuple[dict, list[str], list[dict]]:
    try:
        import fitz
    except ImportError:
        return {}, ["PyMuPDF is unavailable."], []
    warnings: list[str] = []
    artifacts: list[dict] = []
    document = fitz.open(path)
    total_pages = len(document)
    pages = []
    try:
        for index, page in enumerate(document):
            if index >= limits.max_pages:
                warnings.append("PDF pages were truncated by configured limits.")
                break
            # Exclude image payloads: image geometry is used only internally by scan heuristics.
            raw = page.get_text("dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)
            from portable_file_parser.details.pdf_scan import classify_page
            scan = classify_page(page, raw, limits.max_cells)
            blocks = []
            spans = []
            for block in raw.get("blocks", []):
                if block.get("type") == 0:
                    block_text = []
                    for line in block.get("lines", []):
                        for span in line.get("spans", []):
                            block_text.append(span.get("text", ""))
                            spans.append({
                                "text": span.get("text", ""), "bbox": span.get("bbox"),
                                "font": span.get("font"), "size": span.get("size"),
                                "color": span.get("color"), "flags": span.get("flags"),
                            })
                    blocks.append({"bbox": block.get("bbox"), "text": "".join(block_text)})
            images = [
                {"xref": item[0], "width": item[2], "height": item[3], "bits": item[4], "colorspace": item[5], "name": item[7]}
                for item in page.get_images(full=True)
            ]
            tables = []
            if index < limits.max_table_pages and hasattr(page, "find_tables"):
                try:
                    found = page.find_tables()
                    for table in found.tables:
                        rows = table.extract()
                        tables.append({"bbox": list(table.bbox), "rows": rows, "method": "pymupdf_lines"})
                except Exception as exc:
                    warnings.append(f"Page {index + 1} table detection failed: {type(exc).__name__}: {exc}")
            from portable_file_parser.details.pdf_layout import layout_text
            page_item: dict[str, Any] = {
                "page": index + 1,
                "size_points": [page.rect.width, page.rect.height],
                "text": page.get_text("text"),
                "blocks": blocks,
                "spans": spans,
                "images": images,
                "tables": tables,
                "scan_classification": scan,
            }
            if rows_text := layout_text(page):
                page_item["layout_text"] = rows_text
            from portable_file_parser.details.pdf_details import page_review
            review, review_warnings = page_review(page, limits.max_cells)
            page_item.update(review)
            warnings.extend(review_warnings)
            if render_pages and derive_dir is not None:
                derive_dir.mkdir(parents=True, exist_ok=True)
                preview = derive_dir / f"{path.stem}.page-{index + 1}.png"
                page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False).save(preview)
                page_item["preview_path"] = relative_path(preview)
                artifacts.append({"kind": "pdf_page_preview", "page": index + 1, "path": relative_path(preview)})
            pages.append(page_item)
        if total_pages > limits.max_table_pages:
            warnings.append(
                f"PDF table detection was limited to the first {limits.max_table_pages} pages for bounded runtime."
            )
        metadata = json_safe(document.metadata)
    finally:
        document.close()
    warnings.append("PDF reading order, table reconstruction and highlight text mapping are heuristic; signature validation was not performed. Handwritten/image signatures are not automatically identified.")
    return {"page_count": total_pages, "metadata": metadata, "pages": pages}, warnings, artifacts
