"""Registering what a model observed in a file as citable evidence."""

import hashlib
import json
from dataclasses import dataclass, replace

from filemem.agent.evidence.file_stamp import stamp
from filemem.agent.perception.documents.limits import VISUAL_BLOCK_TYPES
from filemem.agent.perception.query_keys import normalized_query_hash
from filemem.agent.service import RunService
from filemem.errors import FileMemError
from filemem.knowledge.policy.contracts import Evidence

_SPEECH_PRODUCER = "builtin.asr.portable"
# Observations by these producers outlive the run: later questions read them
# through the index like any other text.
_DURABLE_PRODUCERS = {"builtin.vision", "builtin.vision.inspect"}
_DURABLE_PREFIXES = (
    "builtin.asr.portable", "builtin.vad.portable.video", "builtin.vision.portable_video",
    "builtin.document.portable", "builtin.mineru.portable", "builtin.office_r2.mineru",
    "builtin.office.visual", "builtin.pdf.visual",
)
_VERSION_CHECKED_PRODUCERS = {"builtin.vision.inspect", "builtin.pdf.visual.joint_query"}
_MAX_CONTEXT_EVIDENCE = 40


def binding_digest(binding):
    return hashlib.sha256(json.dumps(binding, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class _Origin:
    """Where an observation comes from and which request produced it."""

    source_id: str
    resolved: str
    producer: str
    fingerprint: str
    context: str | None
    query_hash: str | None
    representation: str | None
    dependency: dict | None


class ObservationStore(RunService):
    """Registering what a model observed in a file as citable evidence."""

    def register(self, source_id, resolved, result, producer, context=None,
                 processing_fingerprint=None, query_hash_override=None,
                 representation_override=None):
        """Add citable evidence to a result: one unit, or one per observation or frame."""
        dependency, context = self._check_dependency(result, context)
        query_hash = result.pop("_manifest_query_hash", query_hash_override)
        if query_hash is None:
            query_hash = normalized_query_hash(result.get("query"))
        if dependency is not None and query_hash is not None:
            self._trace_query(producer, query_hash, dependency)
        mode = result.get("mode")
        origin = _Origin(
            source_id, resolved, producer,
            processing_fingerprint or self.run.observation_identity.run_fingerprint(producer, mode),
            context, query_hash, mode or representation_override, dependency,
        )
        if isinstance(result.get("observations"), list):
            units, register_unit = result["observations"], self._register_observation
            key, scope = "observations", self._add_source_metadata(origin, result)
        elif isinstance(result.get("frames"), list):
            units, register_unit, key, scope = result["frames"], self._register_frame, "frames", None
        else:
            return self._register_unit(origin, result)
        origin = replace(origin, context=self._unit_context(origin, result, scope))
        registered = [register_unit(origin, unit) for unit in units]
        result[key] = [unit for unit in registered if unit is not None]
        if key == "frames" and not result[key]:
            raise FileMemError(
                "Video observation contained no located frames.",
                "parser_video_decoder",
                1,
            )
        result["evidence"] = [item for unit in result[key] for item in unit.get("evidence", [])]
        self.run.observation_receipts.save(
            source_id, resolved, result, producer,
            query_hash_override=query_hash, processing_fingerprint=origin.fingerprint,
        )
        return result

    @staticmethod
    def _check_dependency(result, context):
        """Recompute how the question was rewritten; stored metadata is not trusted."""
        from filemem.knowledge.evidence.observation_queries import query_dependency

        claimed = result.get("query_dependency")
        dependency = query_dependency(claimed.get("requested_query")) if isinstance(claimed, dict) else None
        if dependency is not None:
            result["query_dependency"] = dependency
            result["query"] = dependency["effective_query"]
            if context and context.startswith("query:"):
                context = "query:" + dependency["effective_query"]
        return dependency, context

    def _trace_query(self, producer, query_hash, dependency):
        self.run.trace.append({
            "event": "query_observation_request", "producer": producer,
            "query_hash": query_hash,
            "dependency": {key: value for key, value in dependency.items()
                           if key not in {"requested_query", "effective_query"}},
            "semantic_support": "not_verified",
        })

    def _add_source_metadata(self, origin, result):
        """Put known file metadata in front of a transcript and bind it to its source.

        Returns a digest of the metadata source, which becomes part of the
        identity of each unit, or None when there is no such metadata.
        """
        if origin.producer != _SPEECH_PRODUCER or not result["observations"]:
            return None
        binding = self.run.app._source_metadata_binding(origin.source_id, origin.resolved)
        metadata = self.run.app._source_file_metadata(origin.source_id, origin.resolved)
        if not metadata or not binding:
            return None
        lines = ["[source file metadata]"] + [
            f"{title}: {metadata[key]}" for key, title in (
                ("source_created_at", "Workbook creation_date"),
                ("source_modified_at", "Workbook modification_date"),
                ("source_metadata_workbook", "Metadata source"),
            ) if metadata.get(key)
        ]
        first = result["observations"][0]
        first["observation"] = "\n".join(lines) + "\n\n" + str(first.get("observation") or "")
        for holder in (result, *result["observations"]):
            holder["_source_metadata_binding"] = binding
        return binding_digest(binding)

    @staticmethod
    def _unit_context(origin, result, metadata_scope):
        context = origin.context or ":".join(
            str(value) for value in (result.get("mode"), result.get("query")) if value not in (None, ""))
        if origin.dependency is not None and context.startswith("query:"):
            return "query:" + origin.dependency["effective_query"]
        suffix = ":processing:" + origin.fingerprint
        if not context.endswith(suffix):
            context += suffix
        return context + (":source-metadata:" + metadata_scope if metadata_scope else "")

    def _register_observation(self, origin, observation):
        if origin.dependency is not None:
            observation["query_dependency"] = origin.dependency
            observation["query"] = origin.dependency["effective_query"]
        self._register_unit(origin, observation)
        markers = observation.get("visual_markers")
        if not isinstance(markers, list):
            markers = [str(block.get("type") or block.get("block_type") or "").casefold()
                       for block in observation.get("blocks", []) if isinstance(block, dict)]
        observation["visual_markers"] = sorted({
            marker for marker in markers if isinstance(marker, str) and marker in VISUAL_BLOCK_TYPES})
        return observation

    def _register_frame(self, origin, frame):
        if not isinstance(frame, dict) or not frame.get("locator"):
            return None
        unit = self._register_unit(origin, {
            "locator": frame["locator"], "observation": frame.get("observation") or "",
            "start": frame.get("start"), "end": frame.get("end")})
        return {**frame, "evidence": unit["evidence"]}

    def _register_unit(self, origin, unit):
        """Register one located observation as evidence of the current file version."""
        version = self.run.app._content_hash(origin.resolved)
        binding = unit.get("_source_metadata_binding")
        if binding is not None and not self.run.app._source_metadata_current(binding):
            raise FileMemError("Observation metadata changed before publication.", "stale_evidence", 4)
        if (origin.producer in _VERSION_CHECKED_PRODUCERS
                and unit.get("source_version") not in (None, version)):
            raise FileMemError("Visual source changed before evidence registration.", "state_changed", 4)
        item, producer_identity = self._evidence(origin, unit, version)
        self.run.labels.setdefault(item.id, len(self.run.labels) + 1)
        self.run.evidence[item.id] = self.run.observations[item.id] = item
        self.run.observation_extractors[item.id] = origin.producer
        self.run.observation_identities[item.id] = producer_identity
        self.run.observation_query_hashes[item.id] = origin.query_hash
        self.run.observation_stamps[item.id] = stamp(item.path)
        self.run.observation_evidence.add(item.id)
        if origin.producer in _DURABLE_PRODUCERS or origin.producer.startswith(_DURABLE_PREFIXES):
            item = self._archive(origin, item, binding)
        # This run keeps every observation; the context policy limits what is
        # sent to the model.
        if len(self.run.evidence) > _MAX_CONTEXT_EVIDENCE:
            self.run.evidence_context_overflow += 1
        unit["evidence"] = [self.run.ledger.wire_evidence(item)]
        return unit

    def _evidence(self, origin, unit, version):
        """Build the evidence item and the identity of the producer behind it."""
        identity = self.run.observation_identity
        locator = unit.get("locator") or "observation"
        start, end = unit.get("start"), unit.get("end")
        if (locator.startswith("segment:") and isinstance(start, (int, float))
                and isinstance(end, (int, float))):
            locator = f"time:{float(start):.3f}-{float(end):.3f}s"
        context = origin.context or ""
        if origin.query_hash is not None:
            context += ":query:" + origin.query_hash
        item = Evidence(
            id=identity.evidence_id(
                origin.source_id, origin.resolved, version, origin.producer, context,
                origin.fingerprint, locator),
            source_id=origin.source_id,
            document_id=hashlib.sha256(f"{origin.source_id}\0{origin.resolved}".encode()).hexdigest(),
            version=version,
            path=str(origin.resolved),
            start_line=1,
            end_line=1,
            text=unit.get("observation") or "",
            locator=locator,
            certifies=(),
        )
        producer_identity = identity.producer_identity(
            origin.producer, unit.get("mode") or origin.representation, origin.fingerprint)
        certifies = self.run.app.certification_for(
            item, origin.producer, producer_identity=producer_identity,
            query_agnostic=origin.query_hash is None and not unit.get("query"),
        )
        return replace(item, certifies=certifies), producer_identity

    def _archive(self, origin, item, binding):
        """Store an observation durably and return it with its indexed position."""
        stored = self.run.observation_archive.save(
            item, origin.producer, context=origin.context, query_hash=origin.query_hash,
            metadata_binding=binding, query_dependency=origin.dependency)
        if stored is None:
            raise FileMemError(
                "The source version changed before its observation could be indexed.",
                "stale_evidence",
                1,
            )
        self.run.tracing.event("reuse", "completed", "persist", stored=1)
        item = replace(item, **stored)
        self.run.ledger.supersede_path(origin.source_id, origin.resolved, item.version)
        self.run.evidence[item.id] = self.run.observations[item.id] = item
        return item
