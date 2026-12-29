"""Claim-certification registries and their per-evidence lookups."""

import hashlib
import json
import stat
from pathlib import Path
from filemem.errors import FileMemError
from filemem.ingestion import portable_pdf_name_shell
from filemem.knowledge.calibration.certification import CLAIM_TYPES, PER_CELL_REFERENCE, certified, levels, load_calibration_registry
from filemem.knowledge.evidence.observations import resolution


class CertificationUseCases:
    """Claim-certification registries and their per-evidence lookups."""

    @staticmethod
    def _make_certification_snapshot(registry, profile):
        from filemem.knowledge.calibration.certification import calibration_material_fingerprint

        return {"schema": "filemem-certification-snapshot/1",
                "mode": "static" if registry is None else "registry",
                "sha256": calibration_material_fingerprint(registry, profile)}

    def certification_snapshot(self):
        """Content-free identity of the currently loaded certification material."""
        with self.lock:
            return dict(self._certification_snapshot)

    @staticmethod
    def _certification_profile_values(settings):
        keys = (
            "knowledge.certification_dataset_id",
            "knowledge.certification_reference_observer",
            "knowledge.certification_reference_version",
            "knowledge.certification_judge_id",
            "knowledge.certification_judge_version",
        )
        return {key: settings.get(key, "") for key in keys}

    @staticmethod
    def _load_certification_registry(settings):
        path = settings.get("knowledge.certification_registry_path", "")
        profile_keys = (
            "knowledge.certification_dataset_id",
            "knowledge.certification_reference_observer",
            "knowledge.certification_reference_version",
            "knowledge.certification_judge_id",
            "knowledge.certification_judge_version",
        )
        profile = [settings.get(key, "") for key in profile_keys]
        if not path:
            return None
        if any(not isinstance(value, str) or not value for value in profile):
            raise FileMemError("An enabled certification registry requires a complete dataset, observer and judge profile.")
        try:
            registry_info = Path(path).lstat()
            if stat.S_ISLNK(registry_info.st_mode) or not stat.S_ISREG(registry_info.st_mode):
                raise FileMemError("Certification registry must be a regular, non-symlink file.")
            if registry_info.st_size > 16 * 1024 * 1024:
                raise FileMemError("Certification registry exceeds the 16 MiB configuration limit.")
            registry = load_calibration_registry(path)
        except FileMemError:
            raise
        except (OSError, ValueError) as exc:
            raise FileMemError("Certification registry could not be validated.") from exc
        per_cell = PER_CELL_REFERENCE in (profile[1], profile[2])
        if per_cell and profile[1] != profile[2]:
            raise FileMemError("Per-cell references require both reference profile fields set to 'per-cell'.")
        if not any(
            cell["dataset_id"] == profile[0]
            and (per_cell or cell["reference_observer"] == profile[1])
            and (per_cell or cell["reference_version"] == profile[2])
            and cell["judge_id"] == profile[3]
            and cell["judge_version"] == profile[4]
            for cell in registry.values()
        ):
            raise FileMemError("Certification profile does not identify any cells in the configured registry.")
        return registry

    @staticmethod
    def _certification_modality(path, media_type=None):
        suffix = Path(path).suffix.casefold()
        if suffix in {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tif", ".tiff"}:
            return "image"
        if suffix in {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac"}:
            return "audio"
        if suffix in {".mp4", ".m4v", ".mov", ".webm", ".mkv", ".gifv"}:
            return "video"
        if suffix in {".pdf", ".docx", ".pptx", ".xlsx", ".odt", ".ods", ".odp"}:
            return "document"
        if suffix in {".csv", ".tsv", ".json", ".jsonl", ".xml", ".ics", ".sqlite", ".db"}:
            return "structured"
        if isinstance(media_type, str) and media_type.startswith("image/"):
            return "image"
        if isinstance(media_type, str) and media_type.startswith("audio/"):
            return "audio"
        if isinstance(media_type, str) and media_type.startswith("video/"):
            return "video"
        return "text"

    def certification_for(self, item, extractor, *, producer_identity=None,
                          query_agnostic=True):
        with self.lock:
            return self._certification_for_locked(
                item, extractor, producer_identity=producer_identity,
                query_agnostic=query_agnostic,
            )

    def _certification_for_locked(self, item, extractor, *, producer_identity=None,
                                  query_agnostic=True):
        """Return capability claims from static policy or an exact selected profile."""
        if extractor == "portable.pdf" and portable_pdf_name_shell(item.path, item.text):
            return certified("builtin.metadata")
        registry = self._certification_registry
        if registry is None:
            return certified(extractor)
        common = self._certification_context_locked(
            item, extractor, producer_identity=producer_identity,
            query_agnostic=query_agnostic,
        )
        if common is None:
            return ()
        return certified(extractor, calibration=registry,
                         identities={claim: common for claim in CLAIM_TYPES})

    def certification_reliability_for(self, item, extractor, claim_type, *,
                                      producer_identity, query_agnostic=True):
        """Exact target-producer source reliability; never action-success proof."""
        from filemem.knowledge.calibration.certification import calibration_identity, lookup_reliability

        with self.lock:
            common = self._certification_context_locked(
                item, extractor, producer_identity=producer_identity,
                query_agnostic=query_agnostic,
            )
            if common is None:
                return None
            identity = calibration_identity(
                producer_id=extractor, claim_type=claim_type, **common,
            )
            if self._cell_registry is not None                     and self._cell_registry.certificate(identity) is not None:
                return self._cell_registry.reliability(identity)
            return lookup_reliability(self._certification_registry, identity=identity)

    @staticmethod
    def _load_cell_registry(settings):
        """Load the configured hashed cell registry; fail closed, None when unset."""
        from filemem.knowledge.calibration.cell_registry_artifact import load_cell_registry

        path = settings.get("knowledge.cell_registry_path", "")
        if not path:
            return None
        try:
            info = Path(path).lstat()
            if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
                raise FileMemError("Cell registry must be a regular, non-symlink file.")
            if info.st_size > 16 * 1024 * 1024:
                raise FileMemError("Cell registry exceeds the 16 MiB configuration limit.")
            return load_cell_registry(path)
        except FileMemError:
            raise
        except (OSError, ValueError) as exc:
            raise FileMemError("Cell registry could not be validated.") from exc

    def cell_reliability_kind_for(self, item, extractor, claim_type, *,
                                  producer_identity, query_agnostic=True):
        """Name the exact-cell reliability input for traces; never a probability."""
        from filemem.knowledge.calibration.calibrated_policy import UNKNOWN_CELL, classify_reliability
        from filemem.knowledge.calibration.certification import calibration_identity

        with self.lock:
            common = self._certification_context_locked(
                item, extractor, producer_identity=producer_identity,
                query_agnostic=query_agnostic,
            )
            if common is None:
                return UNKNOWN_CELL
            identity = calibration_identity(
                producer_id=extractor, claim_type=claim_type, **common,
            )
            return classify_reliability(self._cell_registry, identity)

    def certification_levels_for(self, item, extractor, *, producer_identity=None,
                                 query_agnostic=True):
        """Authoritative three-way capability; indicative never grants support."""
        if extractor == "portable.pdf" and portable_pdf_name_shell(item.path, item.text):
            return levels("builtin.metadata")
        with self.lock:
            if self._certification_registry is None:
                return levels(extractor)
            context = self._certification_context_locked(
                item, extractor, producer_identity=producer_identity,
                query_agnostic=query_agnostic,
            )
            if context is None:
                return {}
            return levels(extractor, calibration=self._certification_registry,
                          identities={claim: context for claim in CLAIM_TYPES})

    def _certification_context_locked(self, item, extractor, *, producer_identity=None,
                                      query_agnostic=True):
        """Derive exact provenance; caller holds the application lock."""
        from filemem.knowledge.evidence.query_contracts import query_contract

        if self._certification_registry is None and self._cell_registry is None:
            return None
        conditioned = query_agnostic is not True
        family = "query_agnostic"
        profile = self._certification_profile
        producer_version = representation_id = prompt_sha256 = media_type = None
        if isinstance(producer_identity, dict):
            expected = query_contract(extractor, producer_identity.get("representation_id"))
            if expected is not None and not conditioned:
                return None
            if conditioned:
                if expected is None or producer_identity.get("query_contract") != expected:
                    return None
                family = expected
            # The processing fingerprint includes producer code, configured
            # model route, representation and packaged prompt assets.
            fingerprint = producer_identity.get("producer_fingerprint")
            model_id = producer_identity.get("model_id")
            producer_version = f"{model_id or 'deterministic'}@{fingerprint}" if fingerprint else None
            representation_id = producer_identity.get("representation_id")
            prompt_sha256 = producer_identity.get("prompt_sha256")
        else:
            rows = self.store.db.execute(
                "SELECT coverage,query_hash FROM observation_manifests "
                "WHERE source_id=? AND path=? AND source_version=? "
                "ORDER BY created_at DESC LIMIT 64",
                (item.source_id, item.path, item.version),
            ).fetchall()
            for row in rows:
                try:
                    coverage = json.loads(row["coverage"] or "{}")
                except (TypeError, ValueError):
                    continue
                receipts = coverage.get("units", [])
                if not any(isinstance(unit, dict) and unit.get("evidence_id") == item.id
                           for unit in receipts):
                    continue
                identity = coverage.get("producer_identity")
                if not isinstance(identity, dict) or identity.get("producer_id") != extractor:
                    continue
                expected = query_contract(extractor, identity.get("representation_id"))
                if expected is not None and row["query_hash"] is None:
                    continue
                if row["query_hash"] is not None or conditioned:
                    if (row["query_hash"] is None or expected is None
                            or identity.get("query_contract") != expected):
                        continue
                    family = expected
                    conditioned = True
                fingerprint = identity.get("producer_fingerprint")
                model_id = identity.get("model_id")
                producer_version = f"{model_id or 'deterministic'}@{fingerprint}" if fingerprint else None
                representation_id = identity.get("representation_id")
                prompt_sha256 = identity.get("prompt_sha256")
                break
            if producer_version is None:
                if extractor.startswith((
                    "builtin.vision", "builtin.asr", "builtin.silero_asr",
                    "builtin.mineru", "builtin.office.visual", "builtin.pdf.visual",
                )):
                    # Model/perception outputs require their persisted producer
                    # identity. Never treat a missing manifest as a deterministic
                    # no-prompt extractor.
                    return None
                row = self.store.db.execute(
                    "SELECT extractor_version,media_type FROM extracted_text "
                    "WHERE document_id=? AND extractor=?",
                    (item.document_id, extractor),
                ).fetchone()
                if row is not None:
                    producer_version = row["extractor_version"]
                    media_type = row["media_type"]
                    representation_id = extractor
                    # Deterministic extractors have no model prompt. Keep this
                    # explicit sentinel stable in calibration manifests.
                    prompt_sha256 = hashlib.sha256(b"filemem:no-prompt").hexdigest()
        if not all(isinstance(value, str) and value for value in (
            producer_version, representation_id, prompt_sha256,
        )):
            return None
        if conditioned and family == "query_agnostic":
            return None
        modality = self._certification_modality(item.path, media_type)
        common = {
            "query_contract": family,
            "dataset_id": profile["knowledge.certification_dataset_id"],
            "modality": modality,
            "resolution": resolution(extractor),
            "representation_id": representation_id,
            "producer_version": producer_version,
            "prompt_sha256": prompt_sha256,
            "reference_observer": profile["knowledge.certification_reference_observer"],
            "reference_version": profile["knowledge.certification_reference_version"],
            "judge_id": profile["knowledge.certification_judge_id"],
            "judge_version": profile["knowledge.certification_judge_version"],
        }
        if (common["reference_observer"] == PER_CELL_REFERENCE
                or common["reference_version"] == PER_CELL_REFERENCE):
            return self._per_cell_reference_locked(extractor, common)
        return common

    def _per_cell_reference_locked(self, extractor, common):
        """Resolve one exact reference pair from the registry, or fail closed.

        Only the reference observer/version may vary by cell; every other
        identity field still comes from the live producer and the pinned
        dataset/judge profile. Two different references for the same producer
        cell are ambiguous and yield no calibration identity.
        """
        registry = self._certification_registry or {}
        fixed = ("dataset_id", "modality", "resolution", "representation_id",
                 "producer_version", "prompt_sha256", "judge_id", "judge_version",
                 "query_contract")
        pairs = {
            (cell["reference_observer"], cell["reference_version"])
            for cell in registry.values()
            if cell.get("producer_id") == extractor
            and all(cell.get(key) == common[key] for key in fixed)
        }
        if len(pairs) != 1:
            return None
        observer, version = next(iter(pairs))
        return {**common, "reference_observer": observer, "reference_version": version}
