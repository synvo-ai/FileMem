"""Owner-only application use cases shared by every interface.

One default workspace per state root. Sessions are ephemeral; revision changes
conservatively invalidate all history. External client grants are not implemented."""

import json
import re
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from filemem import __version__
from filemem.errors import FileMemError
from filemem.files.filesystem_tools import identity, safe_stat
from filemem.ingestion import TEXT_SUFFIXES, portable_pdf_name_shell
from filemem.providers.credentials import Credentials
from filemem.providers.audio_gateway import AudioGateway
from filemem.providers.vision_gateway import VisionGateway, vision_active
from filemem.knowledge.policy.engine import KnowledgeEngine
from filemem.knowledge.policy.registry import MANIFESTS, validate_setting
from filemem.providers.reasoning import DEFAULTS as REASONING_DEFAULTS, request_options
from filemem.providers.runtime import ModelGateway, validate_endpoint
from filemem.core.storage import DEFAULTS, SETTING_CHOICES, Store
from filemem.core import session_store
from filemem.providers import request_budget
from filemem.core.result_objects import ResultObjects
from filemem.core.jobs import IndexJobs
from filemem.app.limits import (
    MAX_CONCURRENT_RUNS,
)
from filemem.app.admin.sessions import SessionUseCases
from filemem.app.admin.certification import CertificationUseCases
from filemem.app.admin.sources import SourceUseCases
from filemem.app.admin.operations import OperationsUseCases
from filemem.app.indexing.pipeline import IndexingUseCases
from filemem.app.indexing.catalog import CatalogUseCases
from filemem.app.indexing.catalog_probes import CatalogProbeUseCases
from filemem.app.derived.events import EventUseCases
from filemem.app.derived.entities import EntityUseCases
from filemem.app.retrieval.collect import CollectUseCases
from filemem.app.retrieval.map_extract import MapExtractUseCases
from filemem.app.perception.escalation import EscalationUseCases
from filemem.app.perception.images import ImageUseCases
from filemem.app.perception.video import VideoUseCases
from filemem.app.retrieval.search import SearchUseCases
from filemem.app.retrieval.candidates import CandidateUseCases
from filemem.app.retrieval.documents import DocumentUseCases
from filemem.app.admin.memory import MemoryUseCases
from filemem.app.admin.privacy import PrivacyUseCases
from filemem.app.ask import AskUseCases


class Application(
    SessionUseCases,
    CertificationUseCases,
    SourceUseCases,
    OperationsUseCases,
    IndexingUseCases,
    CatalogUseCases,
    CatalogProbeUseCases,
    EventUseCases,
    EntityUseCases,
    CollectUseCases,
    MapExtractUseCases,
    EscalationUseCases,
    ImageUseCases,
    VideoUseCases,
    SearchUseCases,
    CandidateUseCases,
    DocumentUseCases,
    MemoryUseCases,
    PrivacyUseCases,
    AskUseCases,
):
    def __init__(self, root: Path, gateway=None, knowledge=None, strategy=None):
        from filemem.core.observation_service import ObservationMemory

        self.root = root
        self.store = Store(root)
        initial_settings = self.store.settings()
        self._certification_registry = self._load_certification_registry(
            initial_settings
        )
        # Exact-cell certificates used only for
        # controller gain; never for support/certification capability.
        self._cell_registry = self._load_cell_registry(initial_settings)
        self._certification_profile = self._certification_profile_values(initial_settings)
        self._certification_snapshot = self._make_certification_snapshot(
            self._certification_registry, self._certification_profile,
        )
        self.result_objects = ResultObjects(root)
        self.lock = threading.RLock()
        self.observation_memory = ObservationMemory(self)
        self.index_lock = threading.Lock()
        self.jobs = IndexJobs(self)
        self.credentials = Credentials(root)
        self.gateway = gateway or ModelGateway(self.credentials)
        self.audio_gateway = AudioGateway(self.credentials)
        from filemem.ingestion.speech.local_asr import ASRPool
        self.asr_pool = ASRPool()
        self.vision_gateway = VisionGateway(self.credentials)
        self.knowledge = knowledge or KnowledgeEngine.from_settings(
            self.store.settings()
        )
        self.sessions: dict[str, dict] = {}
        self.run_slots = threading.BoundedSemaphore(MAX_CONCURRENT_RUNS)
        self.strategy = strategy
        self.active_runs: dict[str, tuple[str | None, threading.Event]] = {}
        self._run_views = weakref.WeakSet()
        self.agent_runs: dict[str, dict] = {}
        # Reconciliation watcher telemetry; updated by the daemon-owned worker.
        self.watch_state: dict = {
            "last_pass": None,
            "next_pass": None,
            "degraded": None,
        }
        with self.store.db:
            session_store.prune(self)
            from filemem.runs.recovery import recover_interrupted
            recover_interrupted(self)
        self.result_objects.collect(self.store.db)

    def close(self):
        with self.lock:
            for record in list(self.agent_runs.values()):
                record["run"].cancelled.set()
                record["run"].media_decode_cache.clear()
                if not record["released"]:
                    record["released"] = True
                    self.run_slots.release()
            self.agent_runs.clear()
        self.asr_pool.close()
        self.store.close()

    def _rows(self, sql, args=()):
        return [dict(row) for row in self.store.db.execute(sql, args)]

    def provider_work(self, function, *args, **kwargs):
        """Run slow processing without retaining an outer tool's state lock.

        The callee must use its live authorization/check callbacks at sends and
        the caller must revalidate before committing or returning evidence.
        """
        condition = threading.Condition(self.lock)
        completed = False

        def work():
            nonlocal completed
            try:
                return function(*args, **kwargs)
            finally:
                with condition:
                    completed = True
                    condition.notify_all()

        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="filemem-processing") as pool:
            with condition:
                if self.store.db.in_transaction:
                    raise RuntimeError("Provider work cannot release an open state transaction")
                future = pool.submit(work)
                # Condition releases/restores every recursive RLock acquisition.
                condition.wait_for(lambda: completed)
            return future.result()

    def ping(self):
        """Authenticated process liveness; no catalog/readiness scan or state lock."""
        return {"service": "ready", "version": __version__}

    @contextmanager
    def _representation_write(self, source_id, path, version, signature=None):
        """Publish another representation of pinned bytes, not a policy change.

        Keep the public data generation advancing. Only live runs receiving
        this exact committed transition may refresh their representation refs.
        """
        path = Path(path)
        with self.lock:
            signature = signature or identity(safe_stat(path))
            source = self._source(source_id)
            if not self._allowed(path, source) or identity(safe_stat(path)) != signature:
                raise FileMemError("Representation source changed or was denied.", "stale_evidence", 4)
            before = self.store.revision()
            changes = self.store.db.total_changes
            with self.store.db:
                yield
                changed = self.store.db.total_changes != changes
                if changed:
                    if (self.store.revision() != before or not self._allowed(path, self._source(source_id))
                            or identity(safe_stat(path)) != signature):
                        raise FileMemError("Representation source changed before publication.", "stale_evidence", 4)
                    self.store.bump(representation_only=True)
            if changed:
                update = {"before": before, "after": self.store.revision(),
                          "source_id": source_id, "path": str(path),
                          "version": version, "signature": signature}
                for run in list(self._run_views):
                    pending = run._representation_updates
                    if len(pending) >= 4096:
                        run._representation_updates_overflow = True
                    else:
                        pending.append(update)

    def _changed(self):
        self.store.bump()
        self.asr_pool.clear_cache()
        # Includes uncited contributors and earlier turns, conservatively.
        self.sessions.clear()

    def status(self):
        with self.lock:
            settings = self.store.settings()
            readiness = self._ingestion_readiness()
            return {
                "version": __version__,
                "workspace": "default",
                "service": "ready",
                "model": settings["models.answering.model"] or None,
                "setup_required": not bool(settings["models.answering.model"]),
                "sources": self.store.db.execute(
                    "SELECT count(*) FROM sources WHERE active=1"
                ).fetchone()[0],
                "indexed_documents": self.store.db.execute(
                    "SELECT count(*) FROM documents d JOIN sources s ON s.id=d.source_id WHERE s.active=1"
                ).fetchone()[0],
                "revision": self.store.revision(),
                "policies": self.knowledge.describe(),
                "harness": settings["harness.strategy"],
                "local_asr": dict(self.asr_pool.warmup_status),
                "watch": {
                    "enabled": bool(settings["ingestion.watch"]),
                    "interval_seconds": settings["ingestion.watch.poll_seconds"],
                    "last_pass": self.watch_state["last_pass"],
                    "next_pass": self.watch_state["next_pass"],
                    "degraded": self.watch_state["degraded"],
                },
                "capabilities": {
                    "lexical_search": True,
                    "terminal_chat": True,
                    "full_screen_tui": True,
                    "draft_streaming": True,
                    "tool_calling": True,
                    "cooperative_cancellation": True,
                    "mcp": True,
                    "responses_api": False,
                    "watching": bool(settings["ingestion.watch"]),
                    "vision": vision_active(settings),
                    "retained_sessions": True,
                },
                "coverage": "Last explicit index; each returned document is hash-revalidated.",
                "ingestion": readiness,
            }

    def _ingestion_readiness(self):
        """Return a compact, source-versioned ingestion readiness certificate."""
        rows = self.store.db.execute(
            "SELECT s.id AS source_id, s.root, f.path, f.status, f.reason, f.metadata, "
            "CASE WHEN e.extractor='portable.pdf' AND length(e.text)<=1024 "
            "THEN e.text END AS r1_text_probe "
            "FROM sources s LEFT JOIN file_catalog f ON f.source_id=s.id "
            "LEFT JOIN extracted_text e ON e.document_id=f.id "
            "WHERE s.active=1 ORDER BY s.id, f.path"
        ).fetchall()
        by_source = {}
        for row in rows:
            item = by_source.setdefault(row["source_id"], {
                "source_id": row["source_id"], "root": row["root"],
                "discovered": 0, "ready": 0, "partial": 0, "failed": 0,
                "metadata_only": 0, "stale": 0, "r1_required": 0,
                "r1_available": 0, "r1_missing": 0,
                "r1_missing_paths": [], "reasons": [],
            })
            if row["status"] is None:
                continue
            item["discovered"] += 1
            status = row["status"]
            if status == "ready":
                item["ready"] += 1
            elif status == "metadata":
                item["metadata_only"] += 1
            elif status == "failed":
                item["failed"] += 1
            else:
                item["partial"] += 1
            if row["reason"]:
                item["reasons"].append(row["reason"])
            try:
                metadata = json.loads(row["metadata"] or "{}")
                signature = tuple(metadata.get("signature", ()))
                stale = not signature or identity(safe_stat(Path(row["path"]))) != signature
            except (OSError, TypeError, ValueError, KeyError):
                metadata = {}
                stale = True
            source_path = Path(row["path"])
            deterministic_r1 = (
                source_path.suffix.lower() in TEXT_SUFFIXES
                or source_path.suffix.lower().lstrip(".") in {
                    "pdf", "docx", "eml", "pptx", "xlsx", "sqlite", "ics", "ipynb",
                }
                or source_path.name in {"README", "LICENSE", "Makefile", "Dockerfile"}
            )
            if deterministic_r1:
                item["r1_required"] += 1
                try:
                    level = int(metadata.get("level", 0))
                except (TypeError, ValueError):
                    level = 0
                warnings = metadata.get("warnings", ())
                if not isinstance(warnings, (list, tuple)):
                    warnings = ()
                parser_unavailable = any(
                    isinstance(warning, str)
                    and any(marker in warning.lower() for marker in (
                        "pymupdf is unavailable",
                        "parser is unavailable",
                        "portable parser is unavailable",
                    ))
                    for warning in warnings
                )
                has_r1 = (
                    row["status"] in {"ready", "partial"}
                    and level >= 2
                    and not parser_unavailable
                    and not portable_pdf_name_shell(source_path, row["r1_text_probe"])
                )
                if has_r1:
                    item["r1_available"] += 1
                else:
                    item["r1_missing"] += 1
                    if len(item["r1_missing_paths"]) < 20:
                        try:
                            relative = source_path.relative_to(Path(row["root"])).as_posix()
                        except ValueError:
                            relative = source_path.name
                        item["r1_missing_paths"].append(relative[:500])
            if stale:
                item["stale"] += 1
                item["reasons"].append("changed_since_index")
        for item in by_source.values():
            item["state"] = (
                "failed" if item["failed"] else
                "partial" if item["partial"] or item["metadata_only"] or item["stale"]
                or item["r1_missing"] or item["discovered"] == 0 else
                "ready"
            )
            if item["discovered"] == 0:
                item["reasons"].append("no_indexed_files")
            item["reasons"] = sorted(set(item["reasons"]))[:32]
            item["r1_missing_paths"] = sorted(set(item["r1_missing_paths"]))
        sources = list(by_source.values())
        return {
            "parser_backend": self.store.settings().get("ingestion.parser_backend"),
            "generation": self.store.revision(),
            "policy": "require_ready",
            "state": "failed" if any(s["state"] == "failed" for s in sources)
            else "partial" if any(s["state"] == "partial" for s in sources)
            else "ready",
            "sources": sources,
        }

    def config(self):
        with self.lock:
            return self.store.settings()

    def policies(self):
        with self.lock:
            return {
                "available": [dict(item) for item in MANIFESTS],
                "active": self.knowledge.describe(),
            }

    def _require_escalation_enabled(self):
        """Typed refusal under harness.escalation_policy=never, before any provider call."""
        if self.store.settings().get("harness.escalation_policy", "certified") == "never":
            raise FileMemError(
                "Escalation is disabled by harness.escalation_policy=never.",
                "escalation_disabled", 1,
            )

    def _entity_guard_enabled(self):
        return self.store.settings().get("harness.entity_guard", True) is not False

    def configure(self, values: dict):
        values = dict(values)
        if values.get("models.asr.backend") == "local":
            values["models.asr.backend"] = "builtin"  # Legacy input alias.
        if "models.asr.backend" in values:
            backend = values["models.asr.backend"]
            if backend not in ("off", "builtin", "api"):
                raise FileMemError("ASR backend must be off, builtin or api.")
            mode = values.get("ingestion.audio.mode")
            if mode is not None and (
                (backend == "off" and mode == "transcribe")
                or (backend != "off" and mode not in ("off", "transcribe"))
            ):
                raise FileMemError("Conflicting ASR backend and audio mode.")
            # Backend availability controls explicit tools; ingestion mode
            # independently controls automatic work during indexing. Selecting
            # a backend alone must not start processing the corpus.
            values.setdefault("ingestion.audio.mode", "off")
        elif values.get("ingestion.audio.mode") == "vad":
            values["models.asr.backend"] = "off"
        elif values.get("ingestion.audio.mode") == "transcribe":
            with self.lock:
                if self.store.settings()["models.asr.backend"] == "off":
                    values["models.asr.backend"] = "api"
        if not values or any(key not in DEFAULTS for key in values):
            raise FileMemError(
                "Unknown setting. Run filemem config show for supported keys."
            )
        clean = {}
        for key, value in values.items():
            if key == "harness.prompt_profile":
                if not isinstance(value, str) or value not in {"core", "legacy", "batch"}:
                    raise FileMemError("harness.prompt_profile must be core, legacy or batch.")
                clean[key] = value
                continue
            if key == "harness.skills":
                from filemem.core.skills import parse_enabled
                if not isinstance(value, str):
                    raise FileMemError("harness.skills must be a comma-separated string.")
                parse_enabled(value)
                clean[key] = value.strip()
                continue
            if key in ("models.asr.local_workers", "models.asr.local_threads", "models.asr.local_beam_size", "ingestion.video.decode_workers"):
                maximum = 8 if key == "models.asr.local_threads" else 4
                if isinstance(value, str) and value.isascii() and value.isdecimal():
                    value = int(value)
                if type(value) is not int or not 1 <= value <= maximum:
                    raise FileMemError(f"{key} must be an integer from 1 to {maximum}.")
                clean[key] = value
                continue
            if key in ("models.asr.warmup", "models.asr.cache_chunks"):
                if isinstance(value, str) and value.lower() in ("true", "false"):
                    value = value.lower() == "true"
                if type(value) is not bool:
                    raise FileMemError(f"{key} must be true or false.")
                clean[key] = value
                continue
            if key in request_budget.DEFAULTS:
                clean[key] = request_budget.setting(key, value)
                continue
            if key in ("models.answering.stream", "models.answering.stream_usage"):
                if isinstance(value, str) and value.lower() in ("true", "false"):
                    value = value.lower() == "true"
                if type(value) is not bool:
                    raise FileMemError(f"{key} must be true or false.")
                clean[key] = value
                continue
            if key == "models.answering.parallel_tool_calls":
                if isinstance(value, str) and value.lower() in ("true", "false"):
                    value = value.lower() == "true"
                if type(value) is not bool:
                    raise FileMemError(
                        "models.answering.parallel_tool_calls must be true or false."
                    )
                clean[key] = value
                continue
            if key == "models.answering.strict_tool_schema":
                if isinstance(value, str) and value.lower() in ("true", "false"):
                    value = value.lower() == "true"
                if type(value) is not bool:
                    raise FileMemError(
                        "models.answering.strict_tool_schema must be true or false."
                    )
                clean[key] = value
                continue
            if key == "models.answering.vision":
                if isinstance(value, str) and value.lower() in ("true", "false"):
                    value = value.lower() == "true"
                if type(value) is not bool:
                    raise FileMemError("models.answering.vision must be true or false.")
                clean[key] = value
                continue
            if key == "models.vision.backend":
                if value not in ("off", "main", "api", "mineru"):
                    raise FileMemError(
                        "Vision backend must be off, main, api or mineru."
                    )
                clean[key] = value
                continue
            if key == "models.vision.timeout_sec":
                if isinstance(value, str) and value.isdecimal():
                    value = int(value)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 10 or value > 1800:
                    raise FileMemError("Vision timeout must be between 10 and 1800 seconds.")
                clean[key] = int(value)
                continue
            if key == "models.vision.detail_mode":
                if value not in ("off", "tables", "pdf_tables"):
                    raise FileMemError("Vision detail mode must be off, tables or pdf_tables.")
                clean[key] = value
                continue
            if key == "models.vision.max_output_tokens":
                if isinstance(value, str) and value.isdecimal():
                    value = int(value)
                if type(value) is not int or not 128 <= value <= 8192:
                    raise FileMemError("Vision output tokens must be an integer from 128 to 8192.")
                clean[key] = value
                continue
            if key == "models.answering.temperature":
                if isinstance(value, str) and value != "provider_default":
                    try:
                        value = float(value)
                    except ValueError:
                        value = None
                if value != "provider_default" and (
                        isinstance(value, bool) or not isinstance(value, (int, float))
                        or not 0 <= value <= 2):
                    raise FileMemError("Answering temperature must be provider_default or a number from 0 to 2.")
                clean[key] = value if value == "provider_default" else float(value)
                continue
            if key == "models.answering.review_sampling_mode":
                if value not in ("provider_default", "greedy"):
                    raise FileMemError("Review sampling mode must be provider_default or greedy.")
                clean[key] = value
                continue
            if key == "models.vision.sampling_mode":
                if value not in ("provider_default", "greedy"):
                    raise FileMemError("Vision sampling mode must be provider_default or greedy.")
                clean[key] = value
                continue
            if key == "models.vision.max_inspections_per_run":
                if isinstance(value, str) and value.isdecimal():
                    value = int(value)
                if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 128:
                    raise FileMemError(
                        "models.vision.max_inspections_per_run must be an integer from 1 to 128."
                    )
                clean[key] = value
                continue
            if key == "models.vision.max_images_per_request":
                if isinstance(value, str) and value.isdecimal():
                    value = int(value)
                if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 8:
                    raise FileMemError(
                        "models.vision.max_images_per_request must be an integer from 1 to 8."
                    )
                clean[key] = value
                continue
            if key == "ingestion.audio.mode":
                if value not in ("off", "vad", "transcribe"):
                    raise FileMemError("Audio mode must be off, vad or transcribe.")
                clean[key] = value
                continue
            if key == "ingestion.parser_backend":
                if value not in ("legacy", "portable"):
                    raise FileMemError("Parser backend must be legacy or portable.")
                clean[key] = value
                continue
            if key == "ingestion.parser_metadata_files":
                if not isinstance(value, str) or len(value) > 4000 or any(ord(c) < 32 and c not in "\n\r\t" for c in value):
                    raise FileMemError("ingestion.parser_metadata_files must be a bounded newline-separated path list.")
                clean[key] = value
                continue
            if key == "ingestion.catalog.gazetteer_path":
                if (not isinstance(value, str) or len(value) > 1000
                        or any(ord(c) < 32 for c in value)):
                    raise FileMemError("ingestion.catalog.gazetteer_path must be one bounded path or empty.")
                clean[key] = value
                continue
            if key == "sessions.mode":
                if value not in ("session_only", "retained"):
                    raise FileMemError("Session mode must be session_only or retained.")
                clean[key] = value
                continue
            if key == "sessions.retention_days":
                if isinstance(value, str) and value.isdecimal():
                    value = int(value)
                if type(value) is not int or not 1 <= value <= 365:
                    raise FileMemError("Session retention must be 1–365 days.")
                clean[key] = value
                continue
            if key.startswith("harness."):
                if key == "harness.claim_admissibility":
                    if value not in ("strict", "citation_only", "evidence_review"):
                        raise FileMemError("Claim admissibility must be strict, citation_only or evidence_review.")
                elif key == "harness.escalation_policy":
                    if value not in SETTING_CHOICES[key]:
                        raise FileMemError(
                            "Escalation policy must be one of: " + ", ".join(SETTING_CHOICES[key]) + ".")
                elif key == "harness.strict_partial_synthesis":
                    if value not in SETTING_CHOICES[key]:
                        raise FileMemError(
                            "Strict partial synthesis must be one of: " + ", ".join(SETTING_CHOICES[key]) + ".")
                elif key == "harness.ledger_correction_format":
                    if value not in SETTING_CHOICES[key]:
                        raise FileMemError(
                            "Ledger correction format must be one of: " + ", ".join(SETTING_CHOICES[key]) + ".")
                elif key == "harness.publication_gates":
                    if value not in SETTING_CHOICES[key]:
                        raise FileMemError(
                            "Publication gates must be one of: " + ", ".join(SETTING_CHOICES[key]) + ".")
                elif key == "harness.entity_guard":
                    if isinstance(value, str) and value.lower() in ("true", "false", "on", "off"):
                        value = value.lower() in ("true", "on")
                    if type(value) is not bool:
                        raise FileMemError("Harness entity guard must be on/true or off/false.")
                    clean[key] = value
                    continue
                elif key == "harness.strict_verifier":
                    if value not in ("deterministic", "model", "semantic_once", "semantic_adaptive"):
                        raise FileMemError("Strict verifier must be deterministic, model, semantic_once or semantic_adaptive.")
                elif key == "harness.strategy":
                    if value not in ("tool_calling", "single_pass"):
                        raise FileMemError(
                            "Harness strategy must be tool_calling or single_pass."
                        )
                elif key == "harness.tool_surface":
                    if value not in ("legacy", "facade"):
                        raise FileMemError("Harness tool surface must be legacy or facade.")
                elif key == "harness.semantic_verifier":
                    if isinstance(value, str) and value.lower() in ("true", "false"):
                        value = value.lower() == "true"
                    if type(value) is not bool:
                        raise FileMemError("Harness semantic verifier must be true or false.")
                    clean[key] = value
                    continue
                else:
                    bounds = {
                        "harness.max_steps": (1, 100),
                        "harness.max_tool_calls": (1, 100),
                        "harness.max_seconds": (5, 3600),
                        "harness.semantic_review_max_seconds": (1, 1800),
                        "harness.semantic_review_timeout_seconds": (1, 1800),
                        "harness.finalization_reserve_seconds": (0, 300),
                        "harness.media_max_seconds": (0, 3600),
                        "harness.media_reserve_seconds": (0, 300),
                    }[key]
                    if isinstance(value, str) and value.isascii() and value.isdecimal():
                        value = int(value)
                    if type(value) is not int or not bounds[0] <= value <= bounds[1]:
                        raise FileMemError(
                            f"{key} must be an integer from {bounds[0]} to {bounds[1]}."
                        )
                clean[key] = value
                continue
            if key.startswith("knowledge."):
                clean[key] = validate_setting(key, value)
                continue
            elif key == "server.port":
                if isinstance(value, bool):
                    raise FileMemError("Port must be an integer from 1024 to 65535.")
                try:
                    value = int(value)
                except (ValueError, TypeError) as exc:
                    raise FileMemError("Port must be an integer.") from exc
                if not 1024 <= value <= 65535:
                    raise FileMemError("Port must be from 1024 to 65535.")
            elif key == "ingestion.workers":
                if isinstance(value, bool):
                    raise FileMemError("Ingestion workers must be 0 (auto) or 1\u201364.")
                try:
                    value = int(value)
                except (ValueError, TypeError) as exc:
                    raise FileMemError("Ingestion workers must be an integer.") from exc
                if not 0 <= value <= 64:
                    raise FileMemError("Ingestion workers must be 0 (auto) or 1\u201364.")
            elif key == "ingestion.memory_budget_bytes":
                if isinstance(value, bool):
                    raise FileMemError(
                        "Ingestion memory budget must be 0 (auto) or a positive byte count."
                    )
                try:
                    value = int(value)
                except (ValueError, TypeError) as exc:
                    raise FileMemError("Ingestion memory budget must be an integer.") from exc
                if not 0 <= value <= 1 << 40:
                    raise FileMemError(
                        "Ingestion memory budget must be 0 (auto) or a positive byte count."
                    )
            elif key == "ingestion.watch":
                if isinstance(value, str) and value.lower() in ("true", "false"):
                    value = value.lower() == "true"
                if type(value) is not bool:
                    raise FileMemError("ingestion.watch must be true or false.")
            elif key == "ingestion.watch.poll_seconds":
                if isinstance(value, bool):
                    raise FileMemError(
                        "ingestion.watch.poll_seconds must be an integer from 1 to 86400."
                    )
                try:
                    value = int(value)
                except (ValueError, TypeError) as exc:
                    raise FileMemError(
                        "ingestion.watch.poll_seconds must be an integer."
                    ) from exc
                if not 1 <= value <= 86400:
                    raise FileMemError(
                        "ingestion.watch.poll_seconds must be an integer from 1 to 86400."
                    )
            elif key == "ingestion.index.mode":
                if value not in ("eager", "lazy"):
                    raise FileMemError("ingestion.index.mode must be eager or lazy.")
            elif key == "ingestion.vision.mode":
                if value not in ("on_demand", "eager"):
                    raise FileMemError("ingestion.vision.mode must be on_demand or eager.")
            elif (
                not isinstance(value, str)
                or len(value) > 500
                or any(ord(c) < 32 for c in value)
            ):
                raise FileMemError("Setting must be a short single-line string.")
            if key == "ingestion.video.ffmpeg_path" and value and not Path(value).is_absolute():
                raise FileMemError("Video decoder path must be absolute in the daemon filesystem.")
            if key.endswith("base_url"):
                value = validate_endpoint(value)
            if key == "ingestion.audio.vad_model_path" and value and not Path(value).is_absolute():
                raise FileMemError("VAD checkpoint path must be absolute in the daemon filesystem.")
            if key == "models.asr.local_model_path" and value and not Path(value).is_absolute():
                raise FileMemError("Local ASR pack path must be absolute in the daemon filesystem.")
            if key == "models.asr.language" and not re.fullmatch(r"auto|[a-z]{2,3}", value):
                raise FileMemError("ASR language must be auto or a supported two/three-letter language code.")
            if (
                key.endswith("api_key_env")
                and value
                and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value)
            ):
                raise FileMemError("Use an environment variable name, not an API key.")
            clean[key] = value
        with self.lock, self.store.db:
            previous = self.store.settings()
            merged_settings = {**previous, **clean}
            calibration_registry = self._load_certification_registry(merged_settings)
            cell_path_changed = (merged_settings.get("knowledge.cell_registry_path", "")
                                 != previous.get("knowledge.cell_registry_path", ""))
            cell_registry = (self._load_cell_registry(merged_settings)
                             if cell_path_changed else self._cell_registry)
            calibration_profile = self._certification_profile_values(merged_settings)
            calibration_snapshot = self._make_certification_snapshot(
                calibration_registry, calibration_profile,
            )
            # Capabilities are bound to the explicitly configured model/endpoint.
            if any(
                key in clean and clean[key] != previous[key]
                for key in ("models.answering.model", "models.answering.base_url")
            ):
                for key, default in REASONING_DEFAULTS.items():
                    clean.setdefault(key, default)
                for key, default in request_budget.DEFAULTS.items():
                    clean.setdefault(key, default)
            if "models.answering.reasoning_mode" in clean:
                clean.setdefault("models.answering.reasoning_effort", "default")
                clean.setdefault("models.answering.review_reasoning_effort", "inherit")
            request_options({**previous, **clean})
            request_budget.validate({**previous, **clean})
            replacement = (
                KnowledgeEngine.from_settings({**previous, **clean})
                if any(key.startswith("knowledge.") for key in clean)
                else None
            )
            for key, value in clean.items():
                self.store.db.execute(
                    "UPDATE settings SET value=? WHERE key=?", (json.dumps(value), key)
                )
            if any(key.startswith(("models.asr.", "ingestion.audio.", "models.vision.")) and previous[key] != value for key, value in clean.items()):
                if any(key in clean and previous[key] != clean[key] for key in ("models.asr.base_url", "models.asr.model", "models.asr.backend")):
                    self.store.db.execute("DELETE FROM audio_grants")
                self._changed()
            # A changed vision destination/model/backend invalidates prior image grants.
            if any(
                key in clean and previous[key] != clean[key]
                for key in (
                    "models.vision.backend",
                    "models.vision.base_url",
                    "models.vision.model",
                    "models.answering.vision",
                    "models.answering.base_url",
                    "models.answering.model",
                )
            ):
                self.store.db.execute("DELETE FROM vision_grants")
                self.store.db.execute("DELETE FROM image_observations")
                self.store.db.execute("DELETE FROM video_observations")
                self.store.db.execute("DELETE FROM video_memory_nodes")
            if (
                "models.answering.vision" in clean
                and clean["models.answering.vision"] != previous["models.answering.vision"]
            ):
                self._changed()
            if (
                clean.get(
                    "models.answering.base_url", previous["models.answering.base_url"]
                )
                != previous["models.answering.base_url"]
            ):
                self.store.db.execute("UPDATE sources SET cloud_url=NULL")
                self.store.db.execute(
                    "DELETE FROM settings WHERE key LIKE 'approval.%'"
                )
            # Pure tuning applies to new runs; it is not a permission revision.
            if (
                clean.get(
                    "models.answering.base_url", previous["models.answering.base_url"]
                )
                != previous["models.answering.base_url"]
            ):
                self._changed()
            if replacement is not None:
                self.knowledge = replacement
            self._certification_registry = calibration_registry
            self._cell_registry = cell_registry
            self._certification_profile = calibration_profile
            self._certification_snapshot = calibration_snapshot
            if any(key in clean and clean[key] != previous[key] for key in (
                "models.asr.backend", "models.asr.local_model_path", "models.asr.language",
                "models.asr.local_workers", "models.asr.local_threads", "models.asr.local_beam_size",
            )):
                from filemem.ingestion.speech.local_asr import ASRPool
                old_pool = self.asr_pool
                self.asr_pool = ASRPool()
                old_pool.close()
            return {
                "settings": self.store.settings(),
                "restart_required": "server.port" in clean,
            }

    def cancel_run(self, session: str):
        if not re.fullmatch(r"[a-f0-9]{32}", session):
            raise FileMemError("Session ID must be a 32-character hex identifier.")
        with self.lock:
            for run_id, (owner_session, signal) in self.active_runs.items():
                if owner_session == session:
                    signal.set()
                    return {
                        "run_id": run_id,
                        "status": "cancellation_requested",
                        "note": "Cooperative; an already-sent provider request may still finish.",
                    }
        raise FileMemError("No active cancellable agent run for this session.")
