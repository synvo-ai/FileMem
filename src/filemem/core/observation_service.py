"""Application-owned, bounded memory of canonical query-agnostic observations."""

import hashlib
import json
import re
import time
from dataclasses import replace

from filemem.errors import FileMemError
from filemem.knowledge.policy.contracts import Evidence
from filemem.knowledge.evidence.observations import POLICY_VERSION, resolution

MAX_OBSERVATIONS = 4096


class ObservationMemory:
    def __init__(self, app):
        self.app = app

    def provenance(self, item, *, memo=None):
        """Resolve canonical unit identity, never the last producer appended to a file.

        ``memo`` is an optional caller-owned dictionary that shares the
        per-document base-extractor lookup within one locked pass. The caller
        discards it before releasing the application lock; nothing is retained.
        """
        row = self.app.store.db.execute(
            "SELECT u.document_id,u.version,u.text,u.locator,u.extractor,u.extractor_version,u.fields "
            "FROM evidence_units u WHERE u.id=?", (item.id,),
        ).fetchone()
        if row is not None:
            if (row["document_id"], row["version"], row["text"], row["locator"]) != (
                    item.document_id, item.version, item.text, item.locator):
                return None
            try:
                fields = json.loads(row["fields"])
            except (ValueError, TypeError):
                return None
            if not isinstance(fields, dict):
                return None
            context = fields.get("context", "")
            if not isinstance(context, str):
                return None
            query_hash = fields.get("query_hash")
            if query_hash is not None and (not isinstance(query_hash, str)
                                           or not re.fullmatch(r"[a-f0-9]{64}", query_hash)):
                return None
            conditioned = (resolution(row["extractor"]) == "R4"
                           or query_hash is not None
                           or context.startswith(("query:", "pdf-visual-query:"))
                           or ":query:" in context)
            if self.app.store.db.execute(
                "SELECT 1 FROM observations WHERE evidence_id=? AND query_hash IS NOT NULL LIMIT 1",
                (item.id,),
            ).fetchone():
                conditioned = True
            return {"extractor": row["extractor"], "extractor_version": row["extractor_version"],
                    "query_agnostic": not conditioned}
        if item.id.startswith("obs:"):
            return None
        chunk = self.app.store.db.execute(
            "SELECT 1 FROM chunks c JOIN documents d ON d.id=c.document_id "
            "WHERE c.id=? AND c.document_id=? AND d.version=?",
            (item.id, item.document_id, item.version),
        ).fetchone()
        if chunk is None:
            return None
        base_key = (item.document_id, item.version)
        if memo is not None and base_key in memo:
            base = memo[base_key]
        else:
            base = self.app.store.db.execute(
                "SELECT DISTINCT extractor,extractor_version FROM evidence_units "
                "WHERE document_id=? AND version=? AND id NOT LIKE 'obs:%' LIMIT 2",
                base_key,
            ).fetchall()
            if memo is not None:
                memo[base_key] = base
        if len(base) == 1:
            return {**dict(base[0]), "query_agnostic": resolution(base[0]["extractor"]) != "R4"}
        if base:
            return None
        row = self.app.store.db.execute(
            "SELECT et.extractor,et.extractor_version FROM chunks c "
            "JOIN extracted_text et ON et.document_id=c.document_id "
            "WHERE c.id=? AND c.document_id=? AND et.version=?",
            (item.id, item.document_id, item.version),
        ).fetchone()
        if row is None:
            return None
        return {**dict(row), "query_agnostic": resolution(row["extractor"]) != "R4"}

    def capture(self, item):
        """Remember canonical indexed evidence, never caller-supplied model prose."""
        with self.app.lock, self.app.store.db:
            producer = self.provenance(item)
            if producer is None or not producer["query_agnostic"]:
                # Live filesystem reads and query-focused perception need a separate
                # provenance contract; do not promote them into indexed memory here.
                return None
            self.app._validate_evidence(item)
            extractor, producer_version = producer["extractor"], producer["extractor_version"]
            content_hash = hashlib.sha256(item.text.encode()).hexdigest()
            identifier = "om_" + hashlib.sha256(json.dumps([
                item.source_id, item.document_id, item.version, item.id, item.locator,
                content_hash, extractor, producer_version, POLICY_VERSION,
            ]).encode()).hexdigest()
            existing = self.app.store.db.execute(
                "SELECT id FROM observations WHERE evidence_id=? AND source_version=? "
                "AND content_hash=? AND extractor=? AND extractor_version=? AND query_hash IS NULL "
                "ORDER BY created_at,id LIMIT 1",
                (item.id, item.version, content_hash, extractor, producer_version),
            ).fetchone()
            if existing is not None:
                identifier = existing[0]
            self.app.store.db.execute(
                "INSERT OR IGNORE INTO observations "
                "(id,evidence_id,source_version,content_hash,extractor,extractor_version,resolution,policy_version,created_at) "
                "VALUES(?,?,?,?,?,?,?,?,?)",
                (identifier, item.id, item.version, content_hash, extractor, producer_version,
                 resolution(extractor), POLICY_VERSION, time.time()),
            )
            self.app.store.db.execute(
                "DELETE FROM observations WHERE id IN (SELECT id FROM observations "
                "ORDER BY created_at DESC,id DESC LIMIT -1 OFFSET ?)", (MAX_OBSERVATIONS,),
            )
            return {"id": identifier, "source_version": item.version,
                    "content_sha256": content_hash, "producer": extractor,
                    "producer_version": producer_version, "resolution": resolution(extractor),
                    "policy_version": POLICY_VERSION, "query_agnostic": True,
                    "kind": "model_observation" if extractor in {"builtin.vision", "builtin.silero_asr"} else "source_extraction"}

    def recall(self, query=None, observation_id=None, source_id=None, limit=5):
        if ((query is None) == (observation_id is None) or type(limit) is not int or not 1 <= limit <= 10
                or (query is not None and (not isinstance(query, str) or not 1 <= len(query) <= 4000))
                or (observation_id is not None and (not isinstance(observation_id, str) or not re.fullmatch(r"om_[a-f0-9]{64}", observation_id)))
                or (source_id is not None and (not isinstance(source_id, str) or not re.fullmatch(r"[a-f0-9]{32}", source_id)))):
            raise FileMemError("Recall requires a query OR observation_id, optional source_id and limit 1–10.", "invalid_tool", 2)
        with self.app.lock:
            if source_id:
                self.app._source(source_id)
            sql = ("SELECT c.id,d.source_id,c.document_id,d.version,d.path,c.start_line,c.end_line,c.text,c.locator,"
                   "o.id AS observation_id,o.source_version,o.content_hash,o.extractor,o.extractor_version,"
                   "et.extractor AS current_extractor,et.extractor_version AS current_extractor_version "
                   "FROM observations o JOIN chunks c ON c.id=o.evidence_id "
                   "JOIN documents d ON d.id=c.document_id "
                   "JOIN extracted_text et ON et.document_id=d.id ")
            params = []
            if query is not None:
                words = list(dict.fromkeys(re.findall(r"\w+", query)))[:32]
                if not words:
                    return []
                sql += "JOIN chunk_fts ON chunk_fts.id=c.id WHERE chunk_fts MATCH ? AND o.query_hash IS NULL "
                params.append(" OR ".join('"' + word + '"' for word in words))
            else:
                sql += "WHERE o.id=? "
                params.append(observation_id)
            if source_id:
                sql += "AND d.source_id=? "
                params.append(source_id)
            sql += "ORDER BY " + ("bm25(chunk_fts)," if query is not None else "") + "o.id LIMIT 200"
            results, validated, seen = [], {}, set()
            for row in self.app.store.db.execute(sql, params).fetchall():
                if (row["id"] in seen or row["version"] != row["source_version"]
                        or hashlib.sha256(row["text"].encode()).hexdigest() != row["content_hash"]):
                    continue
                item = Evidence(**{field: row[field] for field in (
                    "id", "source_id", "document_id", "version", "path", "start_line", "end_line", "text", "locator")})
                producer = self.provenance(item)
                if (producer is None or not producer["query_agnostic"]
                        or row["extractor"] != producer["extractor"]
                        or row["extractor_version"] != producer["extractor_version"]):
                    continue
                try:
                    self.app._validate_evidence(item, validated=validated)
                except FileMemError:
                    # No denied filenames, stale snippets or unavailable counts leak.
                    continue
                results.append(replace(
                    item, certifies=self.app.certification_for(item, row["extractor"])
                ))
                seen.add(item.id)
                if len(results) == limit:
                    break
            return results

    def record_support(self, item, question, claim, claim_type, settings, prompt_hash):
        """Query-specific audit receipt, not a new fact or reusable truth grant."""
        with self.app.lock, self.app.store.db:
            observation = self.capture(item)
            if observation is None:
                return None
            hashed = lambda value: hashlib.sha256(value.encode()).hexdigest()
            fields = [observation["id"], hashed(question), hashed(claim), claim_type,
                      settings["models.answering.model"], settings["models.answering.base_url"], prompt_hash]
            identifier = "cs_" + hashed(json.dumps(fields))
            self.app.store.db.execute(
                "INSERT OR IGNORE INTO observation_support VALUES(?,?,?,?,?,?,?,?,?)",
                [identifier, *fields, time.time()],
            )
            self.app.store.db.execute(
                "DELETE FROM observation_support WHERE id IN (SELECT id FROM observation_support "
                "ORDER BY created_at DESC,id DESC LIMIT -1 OFFSET ?)", (MAX_OBSERVATIONS,),
            )
            return {**observation, "support_receipt": identifier}
