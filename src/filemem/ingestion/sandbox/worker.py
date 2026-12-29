"""Standalone Linux parser worker. Do not import the application in this process."""

import base64
import ctypes
import codecs
import encodings.aliases
import errno
import io
import json
import resource
import signal
import os
import socket
import struct
import sys
import zipfile
import xml.etree.ElementTree as ET
import importlib.util
import pkgutil


VIDEO_KINDS = frozenset({"mp4", "m4v", "mov", "webm", "mkv"})
PDF_MAX_BYTES = 256 * 1024 * 1024
VIDEO_MAX_BYTES = 64 * 1024 * 1024
NOTEBOOK_KINDS = frozenset({"ipynb"})
NOTEBOOK_MAX_BYTES = 16 * 1024 * 1024
CHECKPOINT_KINDS = frozenset({"pt", "pth"})
CHECKPOINT_MAX_BYTES = 64 * 1024 * 1024
AUDIO_PROBE_MAX_BYTES = 128 * 1024 * 1024
IMAGE_CATALOG_MAX_BYTES = 32 * 1024 * 1024

_MPEG_BITRATES = {
    (1, 3): (0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448),
    (1, 2): (0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384),
    (1, 1): (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320),
    (2, 3): (0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256),
    (2, 2): (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160),
    (2, 1): (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160),
}


def _mpeg_frame(data, offset):
    if offset + 4 > len(data):
        return None
    header = int.from_bytes(data[offset:offset + 4], "big")
    if header >> 21 != 0x7FF:
        return None
    version_bits = (header >> 19) & 0b11
    layer = (header >> 17) & 0b11
    bitrate_index = (header >> 12) & 0b1111
    sample_index = (header >> 10) & 0b11
    if version_bits == 1 or layer == 0 or bitrate_index in (0, 15) or sample_index == 3:
        return None
    version = 1 if version_bits == 3 else 2
    bitrate = _MPEG_BITRATES[(version, layer)][bitrate_index] * 1000
    sample_rate = (44100, 48000, 32000)[sample_index]
    if version_bits == 2:
        sample_rate //= 2
    elif version_bits == 0:
        sample_rate //= 4
    padding = (header >> 9) & 1
    if layer == 3:
        frame_bytes = (12 * bitrate // sample_rate + padding) * 4
        samples = 384
    elif layer == 1 and version != 1:
        frame_bytes = 72 * bitrate // sample_rate + padding
        samples = 576
    else:
        frame_bytes = 144 * bitrate // sample_rate + padding
        samples = 1152
    if frame_bytes < 4:
        return None
    return frame_bytes, samples, sample_rate


def _mp3_duration(data):
    end = len(data)
    audio_start = 0
    if data.startswith(b"ID3"):
        if len(data) < 10 or any(value & 0x80 for value in data[6:10]):
            raise ValueError("invalid_id3_header")
        tag_size = sum(data[6 + index] << shift for index, shift in enumerate((21, 14, 7, 0)))
        audio_start = 10 + tag_size + (10 if data[5] & 0x10 else 0)
        if audio_start > end:
            raise ValueError("truncated_id3_tag")
    if end >= 128 and data[end - 128:end - 125] == b"TAG":
        end -= 128
    if end >= 32 and data[end - 32:end - 24] == b"APETAGEX":
        tag_size = int.from_bytes(data[end - 20:end - 16], "little")
        if 32 <= tag_size <= end:
            end -= tag_size

    offset = audio_start
    # Permit a bounded leading padding area before the first MPEG frame.
    first = None
    scan_end = min(end, audio_start + 1024 * 1024)
    while offset < scan_end:
        offset = data.find(b"\xff", offset, scan_end)
        if offset < 0:
            break
        first = _mpeg_frame(data, offset)
        if first is not None:
            break
        offset += 1
    if first is None:
        raise ValueError("mp3_frame_missing")

    duration = 0.0
    frame_count = 0
    frame = first
    while offset < end:
        if frame is None or offset + frame[0] > end:
            raise ValueError("truncated_or_invalid_mp3_frame")
        frame_bytes, samples, sample_rate = frame
        duration += samples / sample_rate
        frame_count += 1
        offset += frame_bytes
        if offset == end:
            break
        frame = _mpeg_frame(data, offset)
        if frame is None:
            raise ValueError("invalid_mp3_frame_sequence")
    if frame_count == 0 or duration <= 0:
        raise ValueError("mp3_duration_unavailable")
    return duration


def audio_duration(data, suffix):
    if not data or len(data) > AUDIO_PROBE_MAX_BYTES:
        raise ValueError("audio_input_limit")
    if suffix == ".wav":
        if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
            raise ValueError("invalid_wav_header")
        riff_end = 8 + int.from_bytes(data[4:8], "little")
        if riff_end < 12 or riff_end > len(data):
            raise ValueError("invalid_wav_size")
        offset = 12
        fmt = None
        data_bytes = 0
        while offset + 8 <= riff_end:
            chunk_id = data[offset:offset + 4]
            chunk_size = int.from_bytes(data[offset + 4:offset + 8], "little")
            chunk_start = offset + 8
            chunk_end = chunk_start + chunk_size
            if chunk_end > riff_end:
                raise ValueError("truncated_wav_chunk")
            if chunk_id == b"fmt ":
                if chunk_size < 16:
                    raise ValueError("invalid_wav_format")
                fmt = struct.unpack_from("<HHIIHH", data, chunk_start)
            elif chunk_id == b"data":
                data_bytes += chunk_size
            offset = chunk_end + (chunk_size & 1)
        if offset != riff_end or fmt is None or data_bytes <= 0:
            raise ValueError("wav_duration_unavailable")
        encoding, channels, rate, byte_rate, block_align, _bits = fmt
        if (encoding != 1 or channels <= 0 or rate <= 0 or block_align <= 0
                or byte_rate != rate * block_align or data_bytes % block_align):
            raise ValueError("unsupported_wav_format")
        return data_bytes / block_align / rate
    if suffix == ".mp3":
        return _mp3_duration(data)
    if suffix in {".mp4", ".m4a"}:
        # Parse the ISO-BMFF container directly. This is metadata-only: locate
        # the audio track's mdhd timescale/duration without invoking ffprobe or
        # decoding AAC samples. Bound every box to its parent and the input.
        def boxes(start, end):
            offset = start
            while offset + 8 <= end:
                size = int.from_bytes(data[offset:offset + 4], "big")
                kind = data[offset + 4:offset + 8]
                header = 8
                if size == 1:
                    if offset + 16 > end:
                        raise ValueError("truncated_mp4_box")
                    size = int.from_bytes(data[offset + 8:offset + 16], "big")
                    header = 16
                elif size == 0:
                    size = end - offset
                if size < header or offset + size > end:
                    raise ValueError("invalid_mp4_box_size")
                yield kind, offset + header, offset + size
                offset += size
            if offset != end:
                raise ValueError("truncated_mp4_box_header")

        def children(start, end, wanted):
            return [payload for kind, payload, box_end in boxes(start, end)
                    if kind == wanted]

        if len(data) < 12 or data[4:8] != b"ftyp":
            raise ValueError("invalid_mp4_header")
        moov_boxes = children(0, len(data), b"moov")
        if not moov_boxes:
            raise ValueError("mp4_moov_missing")
        durations = []
        for moov_start in moov_boxes:
            moov_end = next(box_end for kind, payload, box_end in boxes(0, len(data))
                            if kind == b"moov" and payload == moov_start)
            for mvhd in children(moov_start, moov_end, b"mvhd"):
                if mvhd + 20 > moov_end:
                    raise ValueError("truncated_mp4_mvhd")
                version = data[mvhd]
                if version == 0:
                    movie_timescale = int.from_bytes(data[mvhd + 12:mvhd + 16], "big")
                    movie_duration = int.from_bytes(data[mvhd + 16:mvhd + 20], "big")
                elif version == 1:
                    if mvhd + 32 > moov_end:
                        raise ValueError("truncated_mp4_mvhd")
                    movie_timescale = int.from_bytes(data[mvhd + 20:mvhd + 24], "big")
                    movie_duration = int.from_bytes(data[mvhd + 24:mvhd + 32], "big")
                else:
                    raise ValueError("unsupported_mp4_mvhd_version")
                if movie_timescale and movie_duration:
                    durations.append(movie_duration / movie_timescale)
            for trak_start in children(moov_start, moov_end, b"trak"):
                trak_end = next(box_end for kind, payload, box_end in boxes(moov_start, moov_end)
                                if kind == b"trak" and payload == trak_start)
                mdia_starts = children(trak_start, trak_end, b"mdia")
                for mdia_start in mdia_starts:
                    mdia_end = next(box_end for kind, payload, box_end in boxes(trak_start, trak_end)
                                    if kind == b"mdia" and payload == mdia_start)
                    hdlr_starts = children(mdia_start, mdia_end, b"hdlr")
                    if not hdlr_starts:
                        continue
                    hdlr = hdlr_starts[0]
                    if hdlr + 12 > mdia_end or data[hdlr + 8:hdlr + 12] != b"soun":
                        continue
                    for mdhd in children(mdia_start, mdia_end, b"mdhd"):
                        if mdhd + 24 > mdia_end:
                            raise ValueError("truncated_mp4_mdhd")
                        version = data[mdhd]
                        if version == 0:
                            timescale = int.from_bytes(data[mdhd + 12:mdhd + 16], "big")
                            track_duration = int.from_bytes(data[mdhd + 16:mdhd + 20], "big")
                        elif version == 1:
                            if mdhd + 32 > mdia_end:
                                raise ValueError("truncated_mp4_mdhd")
                            timescale = int.from_bytes(data[mdhd + 20:mdhd + 24], "big")
                            track_duration = int.from_bytes(data[mdhd + 24:mdhd + 32], "big")
                        else:
                            raise ValueError("unsupported_mp4_mdhd_version")
                        if timescale and track_duration:
                            durations.append(track_duration / timescale)
        if not durations:
            raise ValueError("mp4_audio_duration_unavailable")
        return max(durations)
    raise ValueError("unsupported_audio_container")


def die_with_parent():
    """End this worker when the thread that started and awaits it is gone.

    Only for workers whose caller waits in the launching thread: the kernel
    ties the signal to that thread, not to the parent process.
    """
    PR_SET_PDEATHSIG = 1
    ctypes.CDLL(None, use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)


def restrict(*, network_only=False, allow_unix_sockets=False):
    lib = ctypes.CDLL("libseccomp.so.2", use_errno=True)
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_syscall_resolve_name.restype = ctypes.c_int
    lib.seccomp_rule_add.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint,
    ]
    class ScmpArgCmp(ctypes.Structure):
        _fields_ = [
            ("arg", ctypes.c_uint),
            ("op", ctypes.c_int),
            ("datum_a", ctypes.c_uint64),
            ("datum_b", ctypes.c_uint64),
        ]
    lib.seccomp_rule_add_array.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.POINTER(ScmpArgCmp),
    ]
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    # A preliminary network-only filter also protects trusted audio runtime startup.
    # CUDA driver setup may need AF_UNIX IPC; when requested, permit only Unix
    # socket creation while denying every Internet/raw socket family. The final
    # filter is default EPERM: no opens, sockets, process creation or exec.
    denied, permitted = 0x00050000 | errno.EPERM, 0x7FFF0000
    context = lib.seccomp_init(permitted if network_only else denied)
    if not context:
        raise RuntimeError("sandbox_unavailable")
    try:
        names = (
            "read",
            "write",
            "close",
            "fstat",
            "lseek",
            "brk",
            "mmap",
            "mprotect",
            "munmap",
            "mremap",
            "madvise",
            "futex",
            "clock_gettime",
            "gettimeofday",
            "rt_sigaction",
            "rt_sigprocmask",
            "rt_sigreturn",
            "sigaltstack",
            "getpid",
            "gettid",
            "getrandom",
            "exit",
            "exit_group",
            "sched_yield",
            "restart_syscall",
        )
        if network_only and allow_unix_sockets:
            # Workers start with only stdin/stdout pipes, so allowing connect and
            # send syscalls is safe here only because every newly created socket
            # must be AF_UNIX; inherited network sockets are not provided.
            for name in ("socket", "socketpair"):
                number = lib.seccomp_syscall_resolve_name(name.encode())
                comparison = ScmpArgCmp(0, 1, socket.AF_UNIX, 0)  # SCMP_CMP_NE
                if (number >= 0 and lib.seccomp_rule_add_array(
                    context, denied, number, 1, ctypes.byref(comparison)
                ) != 0):
                    raise RuntimeError("sandbox_unavailable")
            names = ("socketcall",)
        elif network_only:
            names = ("socket", "socketpair", "socketcall", "connect", "sendto", "sendmsg", "sendmmsg")
        for name in names:
            number = lib.seccomp_syscall_resolve_name(name.encode())
            if (
                number >= 0
                and lib.seccomp_rule_add(context, denied if network_only else permitted, number, 0) != 0
            ):
                raise RuntimeError("sandbox_unavailable")
        if lib.seccomp_load(context) != 0:
            raise RuntimeError("sandbox_unavailable")
    finally:
        lib.seccomp_release(context)


def docx(data):
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    parts, annotations, warnings = [], [], []
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries = archive.infolist()
        if len(entries) > 2000 or len({e.filename for e in entries}) != len(entries):
            raise ValueError("archive_limits")
        total = 0
        for entry in entries:
            name = entry.filename
            if name.startswith("/") or ".." in name.split("/") or "\\" in name:
                raise ValueError("unsafe_archive")
            total += entry.file_size
            # Ratio test only above the size floor (matches the portable
            # core._check_archive_expansion): small redundant media parts are
            # legitimate; the aggregate cap still bounds total expansion.
            if total > 20 * 1024 * 1024 or (
                entry.file_size > 8 * 1024 * 1024
                and entry.file_size > max(1, entry.compress_size) * 200
            ):
                raise ValueError("archive_limits")
        if "word/document.xml" not in archive.namelist():
            raise ValueError("invalid_docx")
        names = ["word/document.xml"] + sorted(
            name
            for name in archive.namelist()
            if name.startswith("word/")
            and name.endswith(".xml")
            and name.split("/")[-1].startswith(
                ("header", "footer", "footnotes", "endnotes", "comments")
            )
        )
        for name in names:
            raw = archive.read(name)
            markup = raw.replace(b"\x00", b"").upper()
            if b"<!DOCTYPE" in markup or b"<!ENTITY" in markup:
                raise ValueError("unsafe_xml")
            root = ET.fromstring(raw)
            if not root.tag.startswith(ns):
                raise ValueError("invalid_docx_namespace")
            pending = [(root, 0)]
            count = 0
            while pending:
                node, depth = pending.pop()
                count += 1
                if depth > 128 or count > 1000000:
                    raise ValueError("xml_limits")
                pending.extend((child, depth + 1) for child in node)
            for index, paragraph in enumerate(root.iter(ns + "p"), 1):
                text = []

                def visit(node):
                    tag = node.tag.removeprefix(ns)
                    if tag in ("del", "moveFrom"):
                        annotations.append(
                            {
                                "part": name,
                                "paragraph": index,
                                "kind": tag,
                                "author": node.get(ns + "author"),
                                "date": node.get(ns + "date"),
                                "text": "".join(node.itertext()),
                            }
                        )
                        return
                    if tag in ("ins", "moveTo"):
                        annotations.append(
                            {
                                "part": name,
                                "paragraph": index,
                                "kind": tag,
                                "author": node.get(ns + "author"),
                                "date": node.get(ns + "date"),
                                "text": "".join(node.itertext()),
                            }
                        )
                    if tag == "t" and node.text:
                        text.append(node.text)
                    elif tag == "tab":
                        text.append("\t")
                    elif tag in ("br", "cr"):
                        text.append("\n")
                    for child in node:
                        # Nested paragraphs (text boxes) are emitted independently.
                        if child.tag != ns + "p":
                            visit(child)

                visit(paragraph)
                value = "".join(text)
                if name.endswith("comments.xml"):
                    annotations.append(
                        {
                            "part": name,
                            "paragraph": index,
                            "kind": "comment",
                            "text": value,
                        }
                    )
                elif value:
                    parts.append({"locator": f"{name}#p{index}", "text": value})
        warnings.append(
            "Paragraph order, not rendered pages; tables flattened; fields, drawings and external relationships are not evaluated."
        )
    return parts, annotations, warnings


def _form_value(value):
    if isinstance(value, list):
        return ", ".join(filter(None, (_form_value(item) for item in value)))
    text = str(value).strip()
    # Name objects such as /On or /Female are choices; /Off means unselected.
    if text.startswith("/"):
        text = "" if text == "/Off" else text[1:]
    return text[:2000]


def form_fields(page):
    """Filled AcroForm widget values; the text layer omits them."""
    rows = []
    for annotation in (page.get("/Annots") or [])[:2000]:
        widget = annotation.get_object()
        if widget.get("/Subtype") != "/Widget":
            continue
        field, names = widget, []
        for _ in range(16):
            if field.get("/T") is not None:
                names.append(str(field["/T"]))
            if field.get("/Parent") is None:
                break
            field = field["/Parent"].get_object()
        value = widget.get("/V")
        if value is None and widget.get("/Parent") is not None:
            value = widget["/Parent"].get_object().get("/V")
        value = "" if value is None else _form_value(value)
        if value:
            rows.append(f"{'.'.join(reversed(names))[:200] or 'field'}: {value}")
    return list(dict.fromkeys(rows))


def page_images(page):
    """Distinct image XObjects reachable from a page's resources (forms nested ≤3)."""
    seen, pending = set(), [(page.get("/Resources"), 0)]
    while pending and len(seen) < 1000:
        resources, depth = pending.pop()
        resources = resources.get_object() if resources is not None else None
        objects = resources.get("/XObject") if resources else None
        if objects is None:
            continue
        objects = objects.get_object()
        for name in list(objects)[:1000]:
            reference = objects.raw_get(name)
            item = objects[name].get_object()
            key = getattr(reference, "idnum", None) or id(item)
            if item.get("/Subtype") == "/Image":
                seen.add(key)
            elif item.get("/Subtype") == "/Form" and depth < 3:
                pending.append((item.get("/Resources"), depth + 1))
    return len(seen)


def pdf(stream, reader):
    # pypdf seeks through the snapshot; never wrap the full PDF in BytesIO.
    document = reader(stream, strict=True)
    if document.is_encrypted:
        raise ValueError("encrypted_pdf")
    if len(document.pages) > 1000:
        raise ValueError("page_limit")
    parts, warnings = [], []
    output_bytes = 0
    for index, page in enumerate(document.pages, 1):
        layer = page.extract_text() or ""
        fields = form_fields(page)
        text = (
            layer.rstrip() + "\n[form field values]\n" + "\n".join(fields)
            if fields
            else layer
        )
        images = page_images(page)
        if images:
            plural = "image" if images == 1 else "images"
            text = f"[page visuals: {images} embedded {plural} not read as text]\n" + text
        part = {"locator": f"page:{index}", "text": text}
        output_bytes += len(json.dumps(part, ensure_ascii=False).encode("utf-8"))
        # Stop between pages, reserving space for warnings/envelope below 4 MiB.
        if output_bytes > 3 * 1024 * 1024:
            raise ValueError("output_limit")
        parts.append(part)
        if not layer.strip():
            warnings.append(f"page:{index}: no extracted text; OCR was not attempted")
    warnings.append(
        "Text layer and filled form-field values only; figures are not read and "
        "reading order, tables and font encodings may be imperfect."
    )
    return parts, [], warnings


def pdf_page(data, number, pdfium):
    """Render one page to a bounded JPEG for a vision model; never text."""
    document = pdfium.PdfDocument(data)
    try:
        pages = len(document)
        if not 1 <= number <= min(pages, 1000):
            return {"error": "page_range", "pages": pages}
        page = document[number - 1]
        width, height = page.get_size()
        if width <= 0 or height <= 0:
            raise ValueError("page_size")
        # At most 2x, 2000 px on the long side and 4 megapixels.
        scale = min(2.0, 2000 / max(width, height), (4_000_000 / (width * height)) ** 0.5)
        image = page.render(scale=scale).to_pil().convert("RGB")
        output = io.BytesIO()
        image.save(output, "JPEG", quality=90)
    finally:
        document.close()
    return {
        "media_type": "image/jpeg",
        "data": base64.b64encode(output.getvalue()).decode("ascii"),
        "width": image.width,
        "height": image.height,
        "pages": pages,
    }


def main():
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024,) * 2)
    resource.setrlimit(resource.RLIMIT_CPU, (10, 11))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    kind = sys.argv[1]
    reader = None
    if kind == "catalog_counts":
        inventory_kind = sys.argv[2] if len(sys.argv) == 3 else ""
        limits = {"pdf": PDF_MAX_BYTES, "pptx": 64 * 1024 * 1024,
                  "xlsx": 32 * 1024 * 1024}
        if inventory_kind not in limits:
            raise ValueError("unsupported_inventory")
        modules = {}
        for name in ("catalog_inventory", "formats"):
            spec = importlib.util.spec_from_file_location(
                "filemem_builtin_" + name,
                os.path.join(os.path.dirname(__file__), name + ".py"),
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            modules[name] = module
        if inventory_kind == "pdf":
            from pypdf import PdfReader
            reader = PdfReader
        for encoding in ("cp437", "utf-8", "utf-16-be", "utf-16-le", "latin-1"):
            codecs.lookup(encoding)
        limit = limits[inventory_kind]
        if os.fstat(sys.stdin.fileno()).st_size > limit:
            raise ValueError("input_limit")
        data = sys.stdin.buffer.read(limit + 1)
        if len(data) > limit:
            raise ValueError("input_limit")
        restrict()
        count = modules["catalog_inventory"].count_units(
            data, inventory_kind, modules["formats"], reader,
        )
        print(json.dumps({"kind": inventory_kind, "count": count}))
        return
    if kind == "image_catalog":
        from PIL import Image, ImageOps

        spec = importlib.util.spec_from_file_location(
            "filemem_builtin_catalog_image",
            os.path.join(os.path.dirname(__file__), "catalog_image.py"),
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        # Warm every allowed decoder/EXIF path before seccomp denies file opens.
        Image.init()
        for fmt in ("PNG", "JPEG", "GIF", "WEBP"):
            sample = io.BytesIO()
            try:
                Image.new("RGB", (16, 16)).save(sample, fmt, exif=Image.Exif())
            except (KeyError, OSError, TypeError):
                continue
            module.fingerprint(sample.getvalue(), Image, ImageOps)
        if os.fstat(sys.stdin.fileno()).st_size > IMAGE_CATALOG_MAX_BYTES:
            raise ValueError("input_limit")
        data = sys.stdin.buffer.read(IMAGE_CATALOG_MAX_BYTES + 1)
        if len(data) > IMAGE_CATALOG_MAX_BYTES:
            raise ValueError("input_limit")
        restrict()
        print(json.dumps(module.fingerprint(data, Image, ImageOps)))
        return
    if kind == "audio_probe":
        suffix = sys.argv[2] if len(sys.argv) > 2 else ""
        if suffix not in {".wav", ".mp3", ".mp4", ".m4a"}:
            raise ValueError("unsupported_audio_container")
        if os.fstat(sys.stdin.fileno()).st_size > AUDIO_PROBE_MAX_BYTES:
            raise ValueError("input_limit")
        data = sys.stdin.buffer.read(AUDIO_PROBE_MAX_BYTES + 1)
        if len(data) > AUDIO_PROBE_MAX_BYTES:
            raise ValueError("input_limit")
        restrict()
        duration = audio_duration(data, suffix)
        print(json.dumps({"duration_seconds": duration}))
        return
    if kind == "pdf_page":
        import pypdfium2
        from PIL import Image

        # Warm lazy plugin/library loading before seccomp denies file opens.
        blank = pypdfium2.PdfDocument.new()
        blank.new_page(10, 10)
        blank[0].render().to_pil().convert("RGB").save(io.BytesIO(), "JPEG")
        blank.close()
        Image.init()
        number = int(sys.argv[2])
        if os.fstat(sys.stdin.fileno()).st_size > PDF_MAX_BYTES:
            raise ValueError("input_limit")
        data = sys.stdin.buffer.read(PDF_MAX_BYTES)
        restrict()
        encoded = json.dumps(pdf_page(data, number, pypdfium2))
        if len(encoded) > 4 * 1024 * 1024:
            raise ValueError("output_limit")
        print(encoded)
        return
    if kind == "pdf":
        from pypdf import PdfReader

        reader = PdfReader
    formats = None
    if (
        kind in {"eml", "pptx", "xlsx", "ics"} | VIDEO_KINDS
        | NOTEBOOK_KINDS | CHECKPOINT_KINDS
    ):
        # Load only a fixed trusted sibling before seccomp. -I deliberately omits
        # the source tree from import paths; never add user input to sys.path.
        spec = importlib.util.spec_from_file_location(
            "filemem_builtin_formats", os.path.join(os.path.dirname(__file__), "formats.py")
        )
        formats = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(formats)
        if kind == "eml":
            formats.eml(b"Subject: warmup\r\nContent-Type: text/plain; charset=utf-8\r\n\r\nwarmup")
        elif kind == "ics":
            formats.ics(
                b"BEGIN:VCALENDAR\r\nVERSION:2.0\r\nPRODID:-//FileMem//EN\r\n"
                b"BEGIN:VTIMEZONE\r\nTZID:Etc/UTC\r\nEND:VTIMEZONE\r\n"
                # Exercise observance value types (offsets, YEARLY rules, RDATE)
                # so their lazy imports happen before seccomp.
                b"BEGIN:VTIMEZONE\r\nTZID:Warmup/Zone\r\nBEGIN:DAYLIGHT\r\n"
                b"DTSTART:20070311T020000\r\nTZOFFSETFROM:-0500\r\nTZOFFSETTO:-0400\r\n"
                b"RRULE:FREQ=YEARLY;BYMONTH=3;BYDAY=2SU\r\nRDATE:20070311T020000\r\n"
                b"END:DAYLIGHT\r\nEND:VTIMEZONE\r\n"
                b"BEGIN:VEVENT\r\nUID:warmup\r\nSUMMARY:Warmup\r\n"
                b"DTSTART:20260101T000000Z\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n"
            )
    for encoding in ("cp437", "cp1252", "utf-8", "utf-16-be", "utf-16-le", "latin-1"):
        codecs.lookup(encoding)
    if kind == "pdf":
        # PDF font/metadata declarations can request many standard codecs lazily.
        # Resolve the stdlib codec aliases before seccomp denies filesystem opens.
        for encoding in set(encodings.aliases.aliases.values()):
            try:
                codecs.lookup(encoding)
            except LookupError:
                pass
        for module in pkgutil.iter_modules(encodings.__path__):
            try:
                __import__(f"encodings.{module.name}")
            except (ImportError, LookupError):
                pass
    if kind == "eml":
        # Trusted codec imports must finish before filesystem opens are denied.
        # Unknown charsets still receive explicit replacement-decoding warnings.
        for encoding in (
            *(f"cp{number}" for number in range(1250, 1259)),
            "iso-8859-2", "iso-8859-5", "iso-8859-7", "iso-8859-9", "iso-8859-15",
            "koi8-r", "koi8-u", "shift-jis", "euc-jp", "iso2022-jp",
            "gb18030", "gbk", "big5", "euc-kr", "utf-16", "utf-32",
        ):
            codecs.lookup(encoding)
    if kind == "pdf":
        if os.fstat(sys.stdin.fileno()).st_size > PDF_MAX_BYTES:
            raise ValueError("input_limit")
        data = sys.stdin.buffer
    elif kind in VIDEO_KINDS:
        # Video containers are parsed by seeking-free whole-prefix inspection;
        # only the bounded snapshot is read, never the original path.
        if os.fstat(sys.stdin.fileno()).st_size > VIDEO_MAX_BYTES:
            raise ValueError("input_limit")
        data = sys.stdin.buffer.read(VIDEO_MAX_BYTES + 1)
        if len(data) > VIDEO_MAX_BYTES:
            raise ValueError("input_limit")
    elif kind in NOTEBOOK_KINDS | CHECKPOINT_KINDS:
        limit = (
            NOTEBOOK_MAX_BYTES if kind in NOTEBOOK_KINDS else CHECKPOINT_MAX_BYTES
        )
        if os.fstat(sys.stdin.fileno()).st_size > limit:
            raise ValueError("input_limit")
        data = sys.stdin.buffer.read(limit + 1)
        if len(data) > limit:
            raise ValueError("input_limit")
    else:
        input_limit = {
            "pptx": 64 * 1024 * 1024,
            "eml": 16 * 1024 * 1024,
        }.get(kind, 2 * 1024 * 1024)
        data = sys.stdin.buffer.read(input_limit + 1)
        if len(data) > input_limit:
            raise ValueError("input_limit")
    restrict()
    if kind == "probe":
        checks = []
        for operation in (
            lambda: os.open("/etc/passwd", os.O_RDONLY),
            lambda: socket.socket(),
            lambda: os.fork(),
        ):
            try:
                operation()
                checks.append(False)
            except PermissionError:
                checks.append(True)
        print(json.dumps({"restricted": all(checks)}))
        return
    if kind in VIDEO_KINDS:
        parts, annotations, warnings = formats.video(data, kind)
    elif formats is not None:
        parts, annotations, warnings = getattr(formats, kind)(data)
    else:
        parts, annotations, warnings = docx(data) if kind == "docx" else pdf(data, reader)
    result = {"segments": parts, "annotations": annotations, "warnings": warnings}
    encoded = json.dumps(result, ensure_ascii=False)
    if len(encoded.encode()) > 4 * 1024 * 1024:
        raise ValueError("output_limit")
    print(encoded)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # Neither input text nor parser exception bodies belong in logs.
        print('{"error":"parser_or_sandbox_failure"}')
        sys.exit(1)
