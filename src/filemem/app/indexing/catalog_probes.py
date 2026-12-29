"""Cheap per-file probes that fill catalog fields."""

import io
import os
import stat
import tempfile
import zipfile
from datetime import datetime
from filemem.errors import FileMemError
from filemem.files.filesystem_tools import identity, safe_stat
from filemem.ingestion import TEXT_SUFFIXES, VIDEO_SUFFIXES
from filemem.ingestion.media import video as video_media
from filemem.ingestion.capabilities import CAPABILITIES
from filemem.ingestion.sniff import HEAD_BYTES as SNIFF_BYTES, sniff as sniff_media
from filemem.ingestion.rich import probe_audio_duration_snapshot, probe_document_inventory_snapshot, probe_image_catalog_snapshot, IMAGE_CATALOG_MAX_BYTES
from filemem.ingestion.speech.audio import MAX_AUDIO_BYTES
from filemem.core.security import hash_file, open_source
from filemem.app.limits import (
    CATALOG_DIGEST_MAX_BYTES,
    DETECTABLE_SUFFIXES,
    OOXML_PEEK_BYTES,
)
from filemem.app.support import digest


class CatalogProbeUseCases:
    """Cheap per-file probes that fill catalog fields."""

    def _signature_version(self, path, info=None):
        """Content-independent version for metadata-only documents."""
        info = info if info is not None else safe_stat(path)
        return digest(f"{path}\0{identity(info)}")

    @staticmethod
    def _image_catalog_projection(metadata):
        """File-metadata projection of catalog-measured image fields (no new I/O).

        ``taken_at`` is the catalog's explicit original time (workbook assertion
        or EXIF DateTimeOriginal), never ctime/mtime; unknown stays ``None``.
        Pixel size comes from the measured image probe. This is file metadata,
        not visual content, and is certified only as such.
        """
        original = metadata.get("original_time")
        provenance = metadata.get("original_time_provenance") or {}
        measured = metadata.get("phash_provenance") or {}
        dimensions = measured.get("status") == "measured"
        return {
            "taken_at": original if isinstance(original, str) else None,
            "taken_at_source": provenance.get("method") if isinstance(original, str) else None,
            "width": measured.get("width") if dimensions else None,
            "height": measured.get("height") if dimensions else None,
        }

    @staticmethod
    def _project_original_time(metadata):
        """Original-time projection: explicit workbook wins, then EXIF; never ctime/mtime."""
        created = metadata.get("source_created_at")
        exif = metadata.get("exif_original_time") or {}
        if metadata.get("source_metadata_match") == "matched" and isinstance(created, str) and created:
            try:
                aware = datetime.fromisoformat(created.replace("Z", "+00:00")).utcoffset() is not None
            except ValueError:
                aware = False
            metadata["original_time"] = created
            metadata["original_time_provenance"] = {
                "status": "source_assertion", "method": "explicit_workbook_fields",
                "field": "source_created_at", "workbook": metadata.get("source_metadata_workbook"),
                "sha256": metadata.get("source_metadata_sha256"),
                "timezone": "explicit_offset" if aware else "unknown"}
        elif exif.get("status") == "source_assertion":
            metadata["original_time"] = exif["value"]
            metadata["original_time_provenance"] = {
                "status": "source_assertion", "method": "exif_datetime_original",
                "timezone": exif["timezone"], "source_sha1": exif.get("source_sha1")}
        else:
            metadata["original_time"] = None
            metadata["original_time_provenance"] = {
                "status": "unavailable", "reason": "no_explicit_original_time",
                "excluded": "filesystem ctime/mtime/birthtime are not original-source times"}

    def _probe_catalog_video_duration(self, path, expected_info, check, metadata):
        """Bounded container duration via the host ffprobe on a no-follow fd; no frame decode."""
        probe = video_media.ffprobe_path(self.store.settings().get("ingestion.video.ffmpeg_path", ""))
        if probe is None:
            metadata["duration_probe"] = {"status": "unavailable", "reason": "ffprobe_unavailable"}
            return
        try:
            check()
            with open_source(path) as (fd, media):
                if identity(media) != identity(expected_info):
                    raise FileMemError("Video changed before duration probe.", "state_changed", 4)
                duration = video_media.probe_duration(probe, fd, check)
                if identity(os.fstat(fd)) != identity(expected_info) or identity(safe_stat(path)) != identity(expected_info):
                    raise FileMemError("Video changed during duration probe.", "state_changed", 4)
        except (FileMemError, OSError) as exc:
            if isinstance(exc, FileMemError) and exc.code in {"cancelled", "state_changed", "permission_denied"}:
                raise
            metadata["duration_probe"] = {"status": "unavailable", "reason": "video_duration_probe_failed"}
            return
        if duration is None:
            metadata["duration_probe"] = {"status": "unavailable", "reason": "container_duration_unavailable"}
            return
        metadata["duration_seconds"] = duration
        metadata["duration_provenance"] = {
            "producer": "host.ffprobe", "version": "1", "status": "measured",
            "method": "container_format_or_video_stream_duration"}

    def _probe_catalog_fields(self, path, expected_info, check, metadata):
        """Zero-model R0 fields: content-signature modality, SHA-1 digest, image dHash/EXIF GPS.

        Unknowns stay explicit; no model, network, geocoder or suffix-only proof.
        """
        suffix = path.suffix.lower()
        head = CatalogProbeUseCases._read_head(path)
        detected = sniff_media(head)
        modality, basis = None, "no_content_signature"
        if detected in {".png", ".jpg", ".gif", ".webp"}:
            modality = "image"
        elif detected == ".wav":
            modality = "audio"
        elif detected == ".webm":
            modality = "video"
        elif detected == ".pdf":
            modality = "document"
        elif detected == ".mp3":
            # MPEG frame sync is weak; require ID3 or a matching declared suffix.
            if suffix == ".mp3" or head.startswith(b"ID3"):
                modality = "audio"
            else:
                basis = "weak_signature_without_matching_suffix"
        elif detected in {".mp4", ".mov"}:
            if suffix in {".m4a", ".mp3"}:
                modality = "audio"
            elif suffix in VIDEO_SUFFIXES:
                modality = "video"
            else:
                basis = "iso_bmff_audio_or_video_ambiguous"
        elif detected == ".zip":
            basis = "zip_container_without_native_inventory"
            if (metadata.get("native_inventory") or {}).get("status") == "measured":
                modality, basis = "document", "native_container_inventory"
        if modality is not None and basis == "no_content_signature":
            basis = "content_signature"
        metadata.update({"modality": modality or "unknown", "modality_basis": basis,
                         "detected_container": detected, "sha1": None, "phash": None})
        if modality == "video" and metadata.get("duration_seconds") is None:
            self._probe_catalog_video_duration(path, expected_info, check, metadata)
        if (modality in {"audio", "video"} and metadata.get("duration_seconds") is None
                and "duration_probe" not in metadata):
            metadata["duration_probe"] = {"status": "unavailable",
                                          "reason": "no_zero_model_catalog_duration_probe"}
        image = modality == "image"
        if image and expected_info.st_size > IMAGE_CATALOG_MAX_BYTES:
            metadata["phash_provenance"] = {"status": "unavailable", "reason": "image_catalog_input_limit",
                                            "max_bytes": IMAGE_CATALOG_MAX_BYTES}
            image = False
        elif not image:
            metadata["phash_provenance"] = {"status": "not_applicable", "reason": "not_content_signed_image"}
        if expected_info.st_size > CATALOG_DIGEST_MAX_BYTES:
            metadata["sha1_provenance"] = {"status": "unavailable", "algorithm": "sha1",
                                           "reason": "digest_input_limit", "max_bytes": CATALOG_DIGEST_MAX_BYTES}
            if image:
                metadata["phash_provenance"] = {"status": "unavailable", "reason": "snapshot_unavailable"}
            return
        try:
            check()
            if identity(safe_stat(path)) != identity(expected_info):
                raise FileMemError("Source changed before catalog digest.", "state_changed", 4)
            with tempfile.TemporaryFile() as snapshot:
                value = hash_file(path, destination=snapshot if image else None,
                                  max_bytes=CATALOG_DIGEST_MAX_BYTES, check=check, algorithm="sha1")
                snapshot.flush()
                check()
                if identity(safe_stat(path)) != identity(expected_info):
                    raise FileMemError("Source changed during catalog digest.", "state_changed", 4)
                metadata["sha1"] = value
                metadata["sha1_provenance"] = {
                    "status": "measured", "algorithm": "sha1", "scope": "full_raw_bytes",
                    "bytes": expected_info.st_size, "producer": "builtin.catalog_digest", "version": "1",
                    "purpose": "catalog identity and exact-duplicate grouping; not a security digest"}
                if image:
                    try:
                        fields = probe_image_catalog_snapshot(snapshot)
                    except FileMemError as exc:
                        if exc.code in {"cancelled", "state_changed", "permission_denied"}:
                            raise
                        fields = None
                    if fields is None:
                        metadata["phash_provenance"] = {"status": "unavailable", "reason": "image_catalog_probe_failed"}
                    else:
                        metadata["phash"] = fields["phash"]
                        metadata["phash_provenance"] = {
                            "status": "measured", "algorithm": fields["algorithm"],
                            "producer": fields["producer"], "version": fields["version"],
                            "source_sha1": value, "width": fields["width"], "height": fields["height"]}
                        gps = fields["gps"]
                        metadata["exif_location"] = (
                            {"status": "source_assertion", "method": "exif_gps",
                             "gps_lat": gps["latitude"], "gps_lon": gps["longitude"], "source_sha1": value}
                            if gps else {"status": "unavailable", "reason": "no_valid_exif_gps"})
                        original = fields["original_time"]
                        metadata["exif_original_time"] = (
                            {"status": "source_assertion", "method": "exif_datetime_original",
                             "value": original["local"] + (original["offset"] or ""),
                             "local": original["local"], "offset": original["offset"],
                             "timezone": "explicit_offset" if original["offset"] else "unknown",
                             "source_sha1": value}
                            if original else {"status": "unavailable", "reason": "no_valid_exif_datetime_original"})
                        provenance = metadata.get("location_provenance") or {}
                        if gps and provenance.get("status") != "source_assertion":
                            metadata["gps_lat"], metadata["gps_lon"] = gps["latitude"], gps["longitude"]
                            metadata["location_provenance"] = {
                                "producer": "builtin.image_catalog", "version": "1",
                                "status": "source_assertion", "method": "exif_gps",
                                "source_sha1": value, "unknown_fields": ["place"],
                                "place_reason": "no_offline_reverse_geocoder_configured"}
            check()
            if identity(safe_stat(path)) != identity(expected_info):
                raise FileMemError("Source changed after catalog digest.", "state_changed", 4)
        except (FileMemError, OSError) as exc:
            if isinstance(exc, FileMemError) and exc.code in {"cancelled", "state_changed", "permission_denied"}:
                raise
            metadata.update({"sha1": None, "phash": None})
            metadata["sha1_provenance"] = {"status": "unavailable", "algorithm": "sha1", "reason": "digest_failed"}
            if image:
                metadata["phash_provenance"] = {"status": "unavailable", "reason": "snapshot_unavailable"}
            metadata.pop("exif_location", None)
            metadata.pop("exif_original_time", None)

    @staticmethod
    def _probe_document_inventory(path, expected_info, check):
        kind = path.suffix.lower().lstrip(".")
        if kind not in {"pdf", "pptx", "xlsx"}:
            return {"status": "unavailable" if kind == "docx" else "not_applicable",
                    "reason": "native_pagination_unavailable" if kind == "docx" else "no_native_inventory_probe"}
        limit = CAPABILITIES[kind].max_input_bytes
        if expected_info.st_size > limit:
            return {"status": "unavailable", "reason": "inventory_input_limit", "max_bytes": limit}
        try:
            check()
            if identity(safe_stat(path)) != identity(expected_info):
                raise FileMemError("Source changed before inventory.", "state_changed", 4)
            with tempfile.TemporaryFile() as snapshot:
                source_hash = hash_file(path, destination=snapshot, max_bytes=limit, check=check)
                snapshot.flush()
                check()
                if identity(safe_stat(path)) != identity(expected_info):
                    raise FileMemError("Source changed during inventory.", "state_changed", 4)
                result = probe_document_inventory_snapshot(snapshot, kind)
            check()
            if identity(safe_stat(path)) != identity(expected_info):
                raise FileMemError("Source changed after inventory.", "state_changed", 4)
            return {**result, "source_sha256": source_hash}
        except (FileMemError, OSError) as exc:
            if isinstance(exc, FileMemError) and exc.code in {"cancelled", "state_changed", "permission_denied"}:
                raise
            return {"status": "unavailable", "reason": "native_inventory_probe_failed"}

    @staticmethod
    def _probe_audio_duration(path, expected_info, check):
        """Read bounded audio metadata through the Linux seccomp worker."""
        if expected_info.st_size > MAX_AUDIO_BYTES:
            return {
                "status": "unavailable",
                "reason": "audio_exceeds_probe_byte_limit",
                "max_bytes": MAX_AUDIO_BYTES,
            }
        try:
            descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        except OSError:
            return {"status": "unavailable", "reason": "source_open_failed"}
        try:
            current = os.fstat(descriptor)
            if (not stat.S_ISREG(current.st_mode) or current.st_nlink != 1
                    or identity(current) != identity(expected_info)):
                raise FileMemError(
                    "Audio changed before duration inventory.", "state_changed", 4
                )
            data = bytearray()
            while len(data) <= MAX_AUDIO_BYTES:
                check()
                block = os.read(
                    descriptor, min(1024 * 1024, MAX_AUDIO_BYTES + 1 - len(data))
                )
                if not block:
                    break
                data.extend(block)
            if len(data) > MAX_AUDIO_BYTES:
                return {
                    "status": "unavailable",
                    "reason": "audio_exceeds_probe_byte_limit",
                    "max_bytes": MAX_AUDIO_BYTES,
                }
            final = os.fstat(descriptor)
            if identity(final) != identity(expected_info):
                raise FileMemError(
                    "Audio changed during duration inventory.", "state_changed", 4
                )
        finally:
            os.close(descriptor)
        try:
            detected = sniff_media(bytes(data[:SNIFF_BYTES]))
            actual_suffix = path.suffix.lower()
            audio_container = (
                actual_suffix in {".mp3", ".m4a", ".mp4"}
                and detected == ".mp4"
            )
            if detected and detected != actual_suffix and not audio_container:
                return {
                    "status": "unavailable",
                    "reason": "audio_container_mismatch",
                }
            return probe_audio_duration_snapshot(
                data, ".mp4" if audio_container else actual_suffix,
            )
        except (FileMemError, OSError) as exc:
            if isinstance(exc, FileMemError) and exc.code in {"cancelled", "state_changed"}:
                raise
            return {
                "status": "unavailable",
                "reason": (
                    "audio_duration_probe_unsupported"
                    if isinstance(exc, FileMemError) and exc.code == "unsupported"
                    else "audio_duration_probe_failed"
                ),
            }

    @staticmethod
    def _read_head(path, size=SNIFF_BYTES):
        """Read a bounded header without following links; never raise to callers."""
        try:
            descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        except OSError:
            return b""
        try:
            return os.read(descriptor, size)
        except OSError:
            return b""
        finally:
            os.close(descriptor)

    def _ooxml_kind(self, path):
        """Detect a renamed OOXML file by peeking at a bounded ZIP table."""
        try:
            with open(path, "rb") as stream:
                data = stream.read(OOXML_PEEK_BYTES + 1)
        except OSError:
            return None
        if len(data) > OOXML_PEEK_BYTES:
            return None
        try:
            names = zipfile.ZipFile(io.BytesIO(data)).namelist()
        except Exception:
            return None
        for prefix, kind in (("word/", "docx"), ("xl/", "xlsx"), ("ppt/", "pptx")):
            if any(name.startswith(prefix) for name in names):
                return kind
        return None

    def _extraction_kind(self, path):
        """Resolve the effective extractor suffix, letting content override a wrong one.

        A recognized magic header overrides a mismatched or absent suffix (except a
        bare ZIP, which never overrides a known container); an unknown suffix whose
        content is a ZIP is peeked once for OOXML parts. Reading is bounded and the
        body is never extracted here.
        """
        suffix = path.suffix.lower()
        detected = sniff_media(self._read_head(path))
        if detected in DETECTABLE_SUFFIXES and detected != suffix:
            return detected
        if (
            detected == ".zip"
            and suffix.lstrip(".") not in CAPABILITIES
            and suffix not in TEXT_SUFFIXES
        ):
            kind = self._ooxml_kind(path)
            if kind:
                return "." + kind
        return suffix
