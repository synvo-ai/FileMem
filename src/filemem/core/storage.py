"""Single-owner SQLite authority. Application serializes access to this connection."""

import json
import sqlite3
from pathlib import Path

from filemem.claims.review import DEFAULT_SEMANTIC_REVIEW_MAX_SECONDS, DEFAULT_SEMANTIC_REVIEW_TIMEOUT_SECONDS
from filemem.errors import FileMemError
from filemem.knowledge.policy.registry import POLICY_DEFAULTS
from filemem.providers.reasoning import DEFAULTS as REASONING_DEFAULTS

DEFAULTS = {
    "harness.strategy": "tool_calling",
    # Legacy primitives are an explicit compatibility baseline, not the default.
    "harness.tool_surface": "facade",
    # Legacy facade wording remains selectable.
    "harness.prompt_profile": "core",
    "harness.skills": "",
    "harness.claim_admissibility": "strict",
    # Escalation policy.
    # certified: certification-driven escalation. cert_prior: the same, ordered by
    # how often earlier checks supported each kind of claim. never: refuse every promotion
    # beyond ingestion/R1 and already-indexed observations (typed
    # ``escalation_disabled`` before any provider call; schemas unchanged).
    "harness.escalation_policy": "cert_prior",
    # Owner-only entity guard. False ignores ``owner_only`` (schema unchanged).
    "harness.entity_guard": True,
    "harness.strict_verifier": "semantic_adaptive",
    "harness.semantic_review_max_seconds": DEFAULT_SEMANTIC_REVIEW_MAX_SECONDS,
    "harness.semantic_review_timeout_seconds": DEFAULT_SEMANTIC_REVIEW_TIMEOUT_SECONDS,
    # Opt-in display of the model's unverified wording beside deterministic
    # strict excerpts. Never support; "off" keeps the current output.
    "harness.strict_partial_synthesis": "off",
    # Opt-in provider JSON schema for the one tools-closed strict ledger
    # correction turn. Format constraint only; every gate is unchanged.
    "harness.ledger_correction_format": "json_schema",
    # Citation-only publication gates. "advisory" raises each soft completeness/precision gate
    # once as guidance, then publishes; live access, label identity and strict
    # mode stay enforced. "enforce" keeps every gate blocking.
    "harness.publication_gates": "advisory",
    # Experimental evidence-only semantic verifier; opt in per isolated run.
    "harness.semantic_verifier": False,
    "harness.max_steps": 100,
    "harness.max_tool_calls": 50,
    "harness.max_seconds": 1800,
    "harness.finalization_reserve_seconds": 120,
    "harness.media_max_seconds": 600,
    "harness.media_reserve_seconds": 30,
    "sessions.mode": "session_only",
    "sessions.retention_days": 7,
    **POLICY_DEFAULTS,
    **REASONING_DEFAULTS,
    "models.answering.model": "",
    "models.answering.base_url": "http://127.0.0.1:11434/v1",
    "models.answering.api_key_env": "",
    "models.answering.stream": True,
    # Some OpenAI-compatible SSE endpoints can append one usage-only event.
    "models.answering.stream_usage": False,
    # Provider multi-call responses are opt-in; the harness still executes
    # bounded batches sequentially under ordinary per-tool checks.
    "models.answering.parallel_tool_calls": False,
    # Constrained JSON support is provider-specific; keep it opt-in.
    "models.answering.strict_tool_schema": False,
    "models.answering.context_window_tokens": 0,
    "models.answering.max_output_tokens": 0,
    "models.answering.vision": True,
    "models.vision.backend": "main",
    "models.vision.model": "",
    "models.vision.base_url": "",
    "models.vision.api_key_env": "",
    "models.vision.timeout_sec": 300,
    "models.vision.max_output_tokens": 4096,
    "models.vision.detail_mode": "off",
    "models.vision.sampling_mode": "provider_default",
    # Strict support review is a verifier, so its verdicts should not vary
    # with sampling temperature.
    "models.answering.review_sampling_mode": "greedy",
    # Answering-turn temperature. provider_default sends none (vLLM then uses
    # the model's generation_config, if any); a number 0-2 is sent as is.
    "models.answering.temperature": "provider_default",
    # Lower this for an endpoint that takes fewer images in one request.
    "models.vision.max_images_per_request": 8,
    "models.vision.max_inspections_per_run": 32,
    "ingestion.audio.mode": "transcribe",
    "ingestion.audio.vad_model_path": "",
    "ingestion.workers": 0,
    "ingestion.memory_budget_bytes": 0,
    "ingestion.watch": True,
    "ingestion.watch.poll_seconds": 30,
    # lazy: indexing a whole source leaves speech and captions for later.
    "ingestion.index.mode": "lazy",
    # Legacy parsing is an explicit compatibility backend.
    "ingestion.parser_backend": "portable",
    "ingestion.parser_metadata_files": "",
    # Optional operator-supplied GeoNames-format file for offline catalog place labels.
    "ingestion.catalog.gazetteer_path": "",
    # VLM captions are expensive and non-exhaustive; inspect media on demand
    # unless an operator explicitly opts into eager indexing.
    "ingestion.vision.mode": "on_demand",
    "ingestion.video.ffmpeg_path": "",
    "identity.owner": "",
    "models.asr.model": "",
    "models.asr.base_url": "http://127.0.0.1:8000/v1",
    "models.asr.api_key_env": "",
    "models.asr.backend": "builtin",
    "models.asr.local_model_path": "",
    "models.asr.language": "auto",
    "models.asr.local_workers": 2,
    "models.asr.local_threads": 2,
    "models.asr.local_beam_size": 1,
    "models.asr.warmup": True,
    "models.asr.cache_chunks": True,
    "ingestion.video.decode_workers": 2,
    "server.port": 8420,
}


# Closed value sets for enum settings whose registry arms are implemented here.
SETTING_CHOICES = {"harness.escalation_policy": ("certified", "cert_prior", "never"),
                   "harness.strict_partial_synthesis": ("off", "labelled"),
                   "harness.ledger_correction_format": ("prompt", "json_schema"),
                   "harness.publication_gates": ("advisory", "enforce")}


class Store:
    def __init__(self, root: Path):
        self.db = sqlite3.connect(root / "state.sqlite3", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        version = self.db.execute("PRAGMA user_version").fetchone()[0]
        if version not in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17):
            self.db.close()
            raise FileMemError(
                "Unsupported database schema; use the matching FileMem version."
            )
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            PRAGMA foreign_keys=ON;
            BEGIN IMMEDIATE;
            CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS sources(
                id TEXT PRIMARY KEY, root TEXT NOT NULL UNIQUE, active INTEGER NOT NULL,
                excludes TEXT NOT NULL, cloud_url TEXT);
            CREATE TABLE IF NOT EXISTS denies(path TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS source_exclusions(
                id TEXT PRIMARY KEY, source_id TEXT NOT NULL REFERENCES sources(id),
                path TEXT NOT NULL, UNIQUE(source_id, path));
            CREATE TABLE IF NOT EXISTS retained_sessions(
                id TEXT PRIMARY KEY, payload TEXT NOT NULL,
                updated_at REAL NOT NULL, expires_at REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS session_ids(id TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS jobs(
                id TEXT PRIMARY KEY, source_id TEXT NOT NULL REFERENCES sources(id),
                state TEXT NOT NULL, updated_at REAL NOT NULL, result TEXT, error TEXT,
                paths TEXT);
            CREATE TABLE IF NOT EXISTS audio_grants(
                source_id TEXT PRIMARY KEY REFERENCES sources(id),
                destination TEXT NOT NULL, model TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS vision_grants(
                source_id TEXT PRIMARY KEY REFERENCES sources(id),
                destination TEXT NOT NULL, model TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS job_external_calls(
                job_id TEXT PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE);
            CREATE TABLE IF NOT EXISTS recovery_decisions(
                id TEXT PRIMARY KEY, session_id TEXT NOT NULL,
                state TEXT NOT NULL, expires_at REAL NOT NULL, payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS documents(
                id TEXT PRIMARY KEY, source_id TEXT NOT NULL REFERENCES sources(id),
                path TEXT NOT NULL UNIQUE, version TEXT NOT NULL,
                level INTEGER NOT NULL DEFAULT 1);
            CREATE TABLE IF NOT EXISTS chunks(
                id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id),
                start_line INTEGER NOT NULL, end_line INTEGER NOT NULL, text TEXT NOT NULL,
                locator TEXT);
            CREATE TABLE IF NOT EXISTS evidence_units(
                id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                version TEXT NOT NULL, ordinal INTEGER NOT NULL,
                locator_kind TEXT NOT NULL, locator TEXT NOT NULL, text TEXT NOT NULL,
                fields TEXT NOT NULL, extractor TEXT NOT NULL,
                extractor_version TEXT NOT NULL, warnings TEXT NOT NULL,
                UNIQUE(document_id, version, ordinal));
            CREATE TABLE IF NOT EXISTS observations(
                id TEXT PRIMARY KEY,
                evidence_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
                source_version TEXT NOT NULL, content_hash TEXT NOT NULL,
                extractor TEXT NOT NULL, extractor_version TEXT NOT NULL,
                resolution TEXT NOT NULL, policy_version TEXT NOT NULL,
                created_at REAL NOT NULL);
            CREATE INDEX IF NOT EXISTS observations_evidence ON observations(evidence_id);
            CREATE INDEX IF NOT EXISTS observations_created ON observations(created_at);
            CREATE TABLE IF NOT EXISTS observation_manifests(
                id TEXT PRIMARY KEY, source_id TEXT NOT NULL REFERENCES sources(id),
                path TEXT NOT NULL, source_version TEXT NOT NULL,
                representation TEXT NOT NULL, query_hash TEXT,
                status TEXT NOT NULL, coverage TEXT NOT NULL, warnings TEXT NOT NULL,
                created_at REAL NOT NULL,
                UNIQUE(source_id, path, source_version, representation, query_hash));
            CREATE INDEX IF NOT EXISTS observation_manifests_lookup
                ON observation_manifests(source_id, path, source_version, representation);
            CREATE TABLE IF NOT EXISTS observation_support(
                id TEXT PRIMARY KEY, observation_id TEXT NOT NULL REFERENCES observations(id) ON DELETE CASCADE,
                question_hash TEXT NOT NULL, claim_hash TEXT NOT NULL, claim_type TEXT NOT NULL,
                verifier_model TEXT NOT NULL, verifier_destination TEXT NOT NULL,
                verifier_prompt_hash TEXT NOT NULL, created_at REAL NOT NULL);
            CREATE INDEX IF NOT EXISTS observation_support_parent ON observation_support(observation_id);
            CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(id UNINDEXED, text);
            CREATE VIRTUAL TABLE IF NOT EXISTS path_fts USING fts5(document_id UNINDEXED, path, basename, components);
            CREATE TABLE IF NOT EXISTS memories(
                id TEXT PRIMARY KEY, text TEXT NOT NULL, kind TEXT NOT NULL,
                active INTEGER NOT NULL, created TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS memory_proposals(
                id TEXT PRIMARY KEY, text TEXT NOT NULL, kind TEXT NOT NULL,
                generation INTEGER NOT NULL, support_ids TEXT NOT NULL,
                counterevidence_ids TEXT NOT NULL, lineage TEXT NOT NULL,
                derivation TEXT NOT NULL UNIQUE, status TEXT NOT NULL,
                created TEXT NOT NULL, review_reason TEXT NOT NULL DEFAULT '');
            CREATE TABLE IF NOT EXISTS memory_lineage(
                memory_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
                unit_id TEXT NOT NULL, role TEXT NOT NULL, version TEXT NOT NULL,
                source_id TEXT NOT NULL, path TEXT NOT NULL, locator TEXT,
                PRIMARY KEY(memory_id, unit_id, role));
            CREATE TABLE IF NOT EXISTS memory_derivations(
                derivation TEXT PRIMARY KEY, memory_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE);
            CREATE TABLE IF NOT EXISTS memory_suppressions(
                derivation TEXT PRIMARY KEY, created TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS file_catalog(
                id TEXT PRIMARY KEY, source_id TEXT NOT NULL REFERENCES sources(id),
                path TEXT NOT NULL UNIQUE, metadata TEXT NOT NULL,
                status TEXT NOT NULL, reason TEXT);
            CREATE TABLE IF NOT EXISTS directory_catalog(
                source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
                path TEXT NOT NULL, metadata TEXT NOT NULL,
                PRIMARY KEY(source_id, path));
            CREATE TABLE IF NOT EXISTS extracted_text(
                document_id TEXT PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
                version TEXT NOT NULL, extractor TEXT NOT NULL,
                extractor_version TEXT NOT NULL, media_type TEXT NOT NULL,
                locator_kind TEXT NOT NULL, text TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS extraction_details(
                document_id TEXT PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
                payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS events(
                id TEXT PRIMARY KEY, source_id TEXT NOT NULL REFERENCES sources(id),
                catalog_id TEXT NOT NULL, path TEXT NOT NULL, kind TEXT NOT NULL,
                summary TEXT, t_start_ns INTEGER, t_end_ns INTEGER,
                locator TEXT, producer TEXT NOT NULL,
                place TEXT, actors TEXT NOT NULL DEFAULT '[]',
                subject_entity TEXT, fidelity TEXT NOT NULL DEFAULT 'R0',
                derived_from TEXT, time_basis TEXT, wall_start TEXT, wall_end TEXT);
            CREATE INDEX IF NOT EXISTS chunks_document_start
                ON chunks(document_id, start_line);
            CREATE INDEX IF NOT EXISTS documents_source ON documents(source_id);
            CREATE INDEX IF NOT EXISTS file_catalog_source ON file_catalog(source_id);
            CREATE INDEX IF NOT EXISTS events_source_start ON events(source_id, t_start_ns);
            CREATE TABLE IF NOT EXISTS entities(
                id TEXT PRIMARY KEY, source_id TEXT NOT NULL REFERENCES sources(id),
                catalog_id TEXT NOT NULL, path TEXT NOT NULL, kind TEXT NOT NULL,
                value TEXT NOT NULL, display TEXT, locus TEXT, producer TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS entities_source_value ON entities(source_id, value);
            CREATE TABLE IF NOT EXISTS usage_records(
                id TEXT PRIMARY KEY, source_id TEXT, job_id TEXT, path TEXT,
                operation TEXT NOT NULL, backend TEXT, model TEXT, destination TEXT,
                started_at REAL NOT NULL, duration_ms INTEGER NOT NULL,
                request_bytes INTEGER, response_bytes INTEGER,
                prompt_tokens INTEGER, completion_tokens INTEGER, total_tokens INTEGER,
                detail TEXT);
            CREATE INDEX IF NOT EXISTS usage_source_start
                ON usage_records(source_id, started_at);
            CREATE INDEX IF NOT EXISTS usage_run
                ON usage_records(json_extract(detail, '$.run_id'));
            CREATE TABLE IF NOT EXISTS video_observations(
                id TEXT PRIMARY KEY, source_id TEXT NOT NULL REFERENCES sources(id),
                path TEXT NOT NULL, version TEXT NOT NULL, model TEXT NOT NULL,
                prompt_version TEXT NOT NULL, seconds REAL NOT NULL,
                locator TEXT NOT NULL, observation TEXT NOT NULL, created_at REAL NOT NULL);
            CREATE INDEX IF NOT EXISTS video_observations_lookup
                ON video_observations(source_id, path, version, model, prompt_version, seconds);
            CREATE TABLE IF NOT EXISTS video_memory_nodes(
                id TEXT PRIMARY KEY, source_id TEXT NOT NULL REFERENCES sources(id),
                path TEXT NOT NULL, version TEXT NOT NULL, parent_id TEXT,
                start_s REAL NOT NULL, end_s REAL NOT NULL, depth INTEGER NOT NULL,
                kind TEXT NOT NULL, summary TEXT NOT NULL, facts TEXT NOT NULL,
                sampling TEXT NOT NULL, coverage TEXT NOT NULL,
                model TEXT NOT NULL, prompt_version TEXT NOT NULL, created_at REAL NOT NULL,
                UNIQUE(source_id, path, version, start_s, end_s, kind, parent_id)
            );
            CREATE INDEX IF NOT EXISTS video_memory_nodes_lookup
                ON video_memory_nodes(source_id, path, version, start_s, end_s);
            CREATE TABLE IF NOT EXISTS image_observations(
                id TEXT PRIMARY KEY, source_id TEXT NOT NULL REFERENCES sources(id),
                path TEXT NOT NULL, version TEXT NOT NULL, model TEXT NOT NULL,
                prompt_version TEXT NOT NULL, locator TEXT NOT NULL, region TEXT NOT NULL,
                observation TEXT NOT NULL, blocks TEXT NOT NULL, media_type TEXT NOT NULL,
                width INTEGER, height INTEGER, created_at REAL NOT NULL);
            CREATE INDEX IF NOT EXISTS image_observations_lookup
                ON image_observations(source_id, path, version, model, prompt_version, locator, region);
            CREATE TABLE IF NOT EXISTS evidence_sets(
                id TEXT PRIMARY KEY, spec TEXT NOT NULL, generation INTEGER NOT NULL,
                source_id TEXT, observed INTEGER NOT NULL, exhaustive INTEGER NOT NULL,
                coverage TEXT NOT NULL, created_at REAL NOT NULL);
            CREATE INDEX IF NOT EXISTS evidence_sets_created ON evidence_sets(created_at);
            INSERT OR IGNORE INTO meta VALUES('revision', 0);
            INSERT OR IGNORE INTO meta SELECT 'catalog_revision', value FROM meta WHERE key='revision';
            PRAGMA user_version=17;
            COMMIT;
        """)
        with self.db:
            columns = {row[1] for row in self.db.execute("PRAGMA table_info(jobs)")}
            if "paths" not in columns:
                self.db.execute("ALTER TABLE jobs ADD COLUMN paths TEXT")
            document_columns = {
                row[1] for row in self.db.execute("PRAGMA table_info(documents)")
            }
            if "level" not in document_columns:
                self.db.execute(
                    "ALTER TABLE documents ADD COLUMN level INTEGER NOT NULL DEFAULT 1"
                )
            chunk_columns = {
                row[1] for row in self.db.execute("PRAGMA table_info(chunks)")
            }
            if "locator" not in chunk_columns:
                self.db.execute("ALTER TABLE chunks ADD COLUMN locator TEXT")
            observation_columns = {
                row[1] for row in self.db.execute("PRAGMA table_info(observations)")
            }
            if "representation" not in observation_columns:
                self.db.execute(
                    "ALTER TABLE observations ADD COLUMN representation TEXT NOT NULL DEFAULT 'generic'"
                )
            if "query_hash" not in observation_columns:
                self.db.execute("ALTER TABLE observations ADD COLUMN query_hash TEXT")
            if "metadata" not in observation_columns:
                self.db.execute(
                    "ALTER TABLE observations ADD COLUMN metadata TEXT NOT NULL DEFAULT '{}'"
                )
            proposal_columns = {
                row[1] for row in self.db.execute("PRAGMA table_info(memory_proposals)")
            }
            if "review_reason" not in proposal_columns:
                self.db.execute(
                    "ALTER TABLE memory_proposals ADD COLUMN review_reason TEXT NOT NULL DEFAULT ''"
                )
            event_columns = {
                row[1] for row in self.db.execute("PRAGMA table_info(events)")
            }
            for name, declaration in (
                ("place", "TEXT"),
                ("actors", "TEXT NOT NULL DEFAULT '[]'"),
                ("subject_entity", "TEXT"),
                ("fidelity", "TEXT NOT NULL DEFAULT 'R0'"),
                ("derived_from", "TEXT"),
                ("time_basis", "TEXT"),
                ("wall_start", "TEXT"),
                ("wall_end", "TEXT"),
            ):
                if name not in event_columns:
                    self.db.execute(f"ALTER TABLE events ADD COLUMN {name} {declaration}")
            self.db.execute("UPDATE settings SET value=? WHERE key='models.asr.backend' AND value=?", ('"builtin"', '"local"'))
            if self.db.execute("SELECT 1 FROM settings WHERE key='models.asr.backend'").fetchone() is None:
                mode = self.db.execute("SELECT value FROM settings WHERE key='ingestion.audio.mode'").fetchone()
                if mode and json.loads(mode[0]) == "transcribe":
                    self.db.execute("INSERT INTO settings VALUES('models.asr.backend', ?)", (json.dumps("api"),))
            for key, value in DEFAULTS.items():
                self.db.execute(
                    "INSERT OR IGNORE INTO settings VALUES(?, ?)",
                    (key, json.dumps(value)),
                )

    def settings(self) -> dict:
        return {
            row[0]: json.loads(row[1])
            for row in self.db.execute("SELECT * FROM settings")
        }

    def bump(self, representation_only: bool = False) -> None:
        """Advance the data generation.

        ``representation_only`` marks a same-byte representation write that
        cannot change catalog membership (paths, extensions, directories). Any
        other bump also moves ``catalog_revision``, which stays conservative
        for callers that do not classify their change.
        """
        self.db.execute("UPDATE meta SET value=value+1 WHERE key='revision'")
        if not representation_only:
            self.db.execute(
                "INSERT OR REPLACE INTO meta VALUES('catalog_revision', "
                "(SELECT value FROM meta WHERE key='revision'))"
            )

    def catalog_revision(self) -> int:
        row = self.db.execute(
            "SELECT value FROM meta WHERE key='catalog_revision'"
        ).fetchone()
        # A missing marker means no classification exists: stay strict.
        return row[0] if row is not None else self.revision()

    def revision(self) -> int:
        return self.db.execute(
            "SELECT value FROM meta WHERE key='revision'"
        ).fetchone()[0]

    def close(self) -> None:
        self.db.close()
