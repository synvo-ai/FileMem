"""Owner memories: explicit notes and reviewed proposals."""

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from filemem.errors import FileMemError
from filemem.files.filesystem_tools import identity, safe_stat
from filemem.knowledge.policy.contracts import MemoryProposal
from filemem.app.support import digest


class MemoryUseCases:
    """Owner memories: explicit notes and reviewed proposals."""

    def remember(self, text: str, kind: str = "note"):
        delta = self.knowledge.remember(text, kind)
        with self.lock, self.store.db:
            if (
                self.store.db.execute(
                    "SELECT count(*) FROM memories WHERE active=1"
                ).fetchone()[0]
                >= 100
            ):
                raise FileMemError(
                    "Limit: 100 active memories. Forget unused notes first."
                )
            memory_id = uuid.uuid4().hex
            self.store.db.execute(
                "INSERT INTO memories VALUES(?, ?, ?, 1, ?)",
                (
                    memory_id,
                    delta.text,
                    delta.kind,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            self._changed()
        return {"id": memory_id, "kind": kind, "creator": "owner", "version": 1}

    def propose_memory(
        self,
        text: str,
        kind: str,
        support_unit_ids: list[str],
        counterevidence_unit_ids: list[str] | None = None,
    ) -> MemoryProposal:
        """Validate a corpus-derived memory proposal without persisting it."""
        counterevidence_unit_ids = counterevidence_unit_ids or []
        if (
            not isinstance(text, str)
            or not text.strip()
            or len(text) > 4000
            or kind not in {"observation", "pattern", "hypothesis"}
            or not isinstance(support_unit_ids, list)
            or not 1 <= len(support_unit_ids) <= 64
            or len(set(support_unit_ids)) != len(support_unit_ids)
            or not all(isinstance(item, str) and item for item in support_unit_ids)
            or not isinstance(counterevidence_unit_ids, list)
            or len(counterevidence_unit_ids) > 64
            or len(set(counterevidence_unit_ids)) != len(counterevidence_unit_ids)
            or not all(isinstance(item, str) and item for item in counterevidence_unit_ids)
            or set(support_unit_ids) & set(counterevidence_unit_ids)
        ):
            raise FileMemError(
                "Memory proposals require 1–64 unique support units and distinct counterevidence units.",
                "invalid_input",
                2,
            )
        unit_ids = list(dict.fromkeys(support_unit_ids + counterevidence_unit_ids))
        with self.lock:
            generation = self.store.revision()
            placeholders = ",".join("?" for _ in unit_ids)
            rows = self.store.db.execute(
                "SELECT eu.id, eu.document_id, eu.version, eu.locator, d.source_id, d.path, "
                "s.root, s.active, s.excludes, f.metadata "
                "FROM evidence_units eu JOIN documents d ON d.id=eu.document_id "
                "JOIN sources s ON s.id=d.source_id JOIN file_catalog f ON f.id=d.id "
                f"WHERE eu.id IN ({placeholders})",
                unit_ids,
            ).fetchall()
            by_id = {row["id"]: row for row in rows}
            if len(by_id) != len(unit_ids):
                raise FileMemError("Memory proposal references an unknown evidence unit.", "invalid_input", 2)
            lineage = []
            for unit_id in unit_ids:
                row = by_id[unit_id]
                path = Path(row["path"])
                source = {
                    "id": row["source_id"],
                    "root": row["root"],
                    "active": row["active"],
                    "excludes": row["excludes"],
                }
                info = safe_stat(path)
                if (
                    not self._allowed(path, source)
                    or info is None
                    or tuple(json.loads(row["metadata"])["signature"]) != identity(info)
                ):
                    raise FileMemError("Memory proposal evidence is stale or revoked.", "stale_evidence", 4)
                lineage.append(
                    {
                        "unit_id": row["id"],
                        "source_id": row["source_id"],
                        "document_id": row["document_id"],
                        "version": row["version"],
                        "path": row["path"],
                        "locator": row["locator"],
                    }
                )
            derivation = digest(
                json.dumps(
                    {
                        "text": text.strip(),
                        "kind": kind,
                        "generation": generation,
                        "support": support_unit_ids,
                        "counterevidence": counterevidence_unit_ids,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
            proposal = MemoryProposal(
                id=derivation,
                text=text.strip(),
                kind=kind,
                generation=generation,
                support_unit_ids=tuple(support_unit_ids),
                counterevidence_unit_ids=tuple(counterevidence_unit_ids),
                lineage=tuple(lineage),
                derivation=derivation,
            )
            with self.store.db:
                self.store.db.execute(
                    "INSERT OR IGNORE INTO memory_proposals VALUES(?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, '')",
                    (
                        proposal.id,
                        proposal.text,
                        proposal.kind,
                        proposal.generation,
                        json.dumps(list(proposal.support_unit_ids)),
                        json.dumps(list(proposal.counterevidence_unit_ids)),
                        json.dumps(list(proposal.lineage), ensure_ascii=False),
                        proposal.derivation,
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )
            return proposal

    def commit_memory_proposal(
        self,
        proposal_id: str,
        approve: bool = False,
        expected_generation: int | None = None,
        resolve_counterevidence: bool = False,
        resolve_conflicts: bool = False,
    ):
        """Owner-reviewed, idempotent commit of one validated corpus proposal."""
        if not isinstance(proposal_id, str) or not re.fullmatch(r"[0-9a-f]{32,128}", proposal_id):
            raise FileMemError("Invalid memory proposal id.", "invalid_input", 2)
        if approve is not True:
            raise FileMemError("Explicit owner approval is required to commit a proposal.", "permission_denied", 4)
        with self.lock, self.store.db:
            proposal = self.store.db.execute(
                "SELECT * FROM memory_proposals WHERE id=?", (proposal_id,)
            ).fetchone()
            if proposal is None:
                raise FileMemError("Memory proposal not found.", "invalid_input", 2)
            suppressed = self.store.db.execute(
                "SELECT 1 FROM memory_suppressions WHERE derivation=?",
                (proposal["derivation"],),
            ).fetchone()
            if suppressed is not None:
                raise FileMemError(
                    "Memory derivation was explicitly forgotten and is suppressed.",
                    "memory_suppressed",
                    4,
                )
            if proposal["status"] not in {"pending", "committed"}:
                raise FileMemError("Memory proposal was rejected.", "memory_rejected", 4)
            support_ids = json.loads(proposal["support_ids"])
            counterevidence_ids = json.loads(proposal["counterevidence_ids"])
            conflicts = self._active_memory_conflicts(support_ids, counterevidence_ids)
            if proposal["status"] == "pending" and counterevidence_ids:
                if resolve_counterevidence is not True:
                    raise FileMemError(
                        "Explicit counterevidence resolution is required to commit this proposal.",
                        "memory_conflict",
                        4,
                    )
            if proposal["status"] == "pending" and conflicts:
                if resolve_conflicts is not True:
                    raise FileMemError(
                        "The proposal conflicts with active memory lineage; explicit conflict resolution is required.",
                        "memory_conflict",
                        4,
                    )
            if proposal["status"] == "committed":
                existing = self.store.db.execute(
                    "SELECT memory_id FROM memory_derivations WHERE derivation=?",
                    (proposal["derivation"],),
                ).fetchone()
                return {
                    "id": existing["memory_id"],
                    "state": "committed",
                    "version": 1,
                    "idempotent": True,
                    "conflicts_with": conflicts,
                }
            generation = self.store.revision()
            if expected_generation is not None and expected_generation != generation:
                raise FileMemError("Memory proposal generation is stale.", "stale_set", 4)
            if proposal["generation"] != generation:
                raise FileMemError("Memory proposal generation is stale.", "stale_set", 4)
            lineage = json.loads(proposal["lineage"])
            for item in lineage:
                row = self.store.db.execute(
                    "SELECT eu.version, eu.locator, d.source_id, d.path, s.root, s.active, "
                    "s.excludes, f.metadata FROM evidence_units eu JOIN documents d ON d.id=eu.document_id "
                    "JOIN sources s ON s.id=d.source_id JOIN file_catalog f ON f.id=d.id "
                    "WHERE eu.id=?",
                    (item["unit_id"],),
                ).fetchone()
                if row is None:
                    raise FileMemError("Memory proposal lineage is unavailable.", "stale_evidence", 4)
                path = Path(row["path"])
                source = {"id": row["source_id"], "root": row["root"], "active": row["active"], "excludes": row["excludes"]}
                info = safe_stat(path)
                if (
                    row["version"] != item["version"]
                    or row["locator"] != item["locator"]
                    or info is None
                    or not self._allowed(path, source)
                    or tuple(json.loads(row["metadata"])["signature"]) != identity(info)
                ):
                    raise FileMemError("Memory proposal lineage is stale or revoked.", "stale_evidence", 4)
            existing = self.store.db.execute(
                "SELECT memory_id FROM memory_derivations WHERE derivation=?",
                (proposal["derivation"],),
            ).fetchone()
            if existing is not None:
                self.store.db.execute(
                    "UPDATE memory_proposals SET status='committed' WHERE id=?", (proposal_id,)
                )
                return {
                    "id": existing["memory_id"],
                    "state": "committed",
                    "version": 1,
                    "idempotent": True,
                    "conflicts_with": conflicts,
                }
            memory_id = uuid.uuid4().hex
            self.store.db.execute(
                "INSERT INTO memories VALUES(?, ?, ?, 1, ?)",
                (memory_id, proposal["text"], proposal["kind"], datetime.now(timezone.utc).isoformat()),
            )
            support = set(support_ids)
            for item in lineage:
                self.store.db.execute(
                    "INSERT INTO memory_lineage VALUES(?, ?, ?, ?, ?, ?, ?)",
                    (memory_id, item["unit_id"], "support" if item["unit_id"] in support else "counterevidence", item["version"], item["source_id"], item["path"], item["locator"]),
                )
            self.store.db.execute(
                "INSERT INTO memory_derivations VALUES(?, ?)", (proposal["derivation"], memory_id)
            )
            self.store.db.execute(
                "UPDATE memory_proposals SET status='committed' WHERE id=?", (proposal_id,)
            )
            self._changed()
            return {
                "id": memory_id,
                "state": "committed",
                "version": 1,
                "idempotent": False,
                "conflicts_with": conflicts,
            }

    def _active_memory_conflicts(self, support_unit_ids, counterevidence_unit_ids):
        """Return active memory IDs whose lineage role contradicts this proposal."""
        support = set(support_unit_ids)
        counter = set(counterevidence_unit_ids)
        unit_ids = sorted(support | counter)
        if not unit_ids:
            return []
        placeholders = ",".join("?" for _ in unit_ids)
        rows = self.store.db.execute(
            "SELECT DISTINCT ml.memory_id, ml.unit_id, ml.role "
            "FROM memory_lineage ml JOIN memories m ON m.id=ml.memory_id "
            f"WHERE m.active=1 AND ml.unit_id IN ({placeholders})",
            unit_ids,
        ).fetchall()
        return sorted({
            row["memory_id"]
            for row in rows
            if (row["unit_id"] in support and row["role"] == "counterevidence")
            or (row["unit_id"] in counter and row["role"] == "support")
        })

    def memory_proposals(self, status: str = "pending", limit: int = 100):
        """List bounded owner-review metadata without exposing arbitrary DB rows."""
        if status not in {"pending", "committed", "rejected"}:
            raise FileMemError("Invalid memory proposal status.", "invalid_input", 2)
        if type(limit) is not int or not 1 <= limit <= 100:
            raise FileMemError("Memory proposal limit must be 1–100.", "invalid_input", 2)
        with self.lock:
            rows = self.store.db.execute(
                "SELECT id, text, kind, generation, support_ids, counterevidence_ids, "
                "derivation, status, created, review_reason FROM memory_proposals WHERE status=? "
                "ORDER BY created LIMIT ?",
                (status, limit),
            ).fetchall()
            return [
                {
                    "id": row["id"],
                    "text": row["text"],
                    "kind": row["kind"],
                    "generation": row["generation"],
                    "support_unit_ids": json.loads(row["support_ids"]),
                    "counterevidence_unit_ids": json.loads(row["counterevidence_ids"]),
                    "derivation": row["derivation"],
                    "status": row["status"],
                    "created": row["created"],
                    "review_reason": row["review_reason"],
                    "conflicts_with": self._active_memory_conflicts(
                        json.loads(row["support_ids"]),
                        json.loads(row["counterevidence_ids"]),
                    ),
                }
                for row in rows
            ]

    def reject_memory_proposal(self, proposal_id: str, reason: str = ""):
        """Record an explicit owner rejection; rejection cannot be committed later."""
        if not isinstance(proposal_id, str) or not re.fullmatch(r"[0-9a-f]{32,128}", proposal_id):
            raise FileMemError("Invalid memory proposal id.", "invalid_input", 2)
        if not isinstance(reason, str) or len(reason) > 1000:
            raise FileMemError("Memory rejection reason must be at most 1000 characters.", "invalid_input", 2)
        with self.lock, self.store.db:
            changed = self.store.db.execute(
                "UPDATE memory_proposals SET status='rejected', review_reason=? "
                "WHERE id=? AND status='pending'",
                (reason, proposal_id),
            ).rowcount
            if not changed:
                raise FileMemError("Pending memory proposal not found.", "invalid_input", 2)
            return {"id": proposal_id, "state": "rejected", "reason": reason}

    def memories(self):
        with self.lock, self.store.db:
            rows = self._rows("SELECT * FROM memories WHERE active=1 ORDER BY created")
            visible = []
            invalidated = False
            for memory in rows:
                lineage = self.store.db.execute(
                    "SELECT source_id, path, version FROM memory_lineage WHERE memory_id=?",
                    (memory["id"],),
                ).fetchall()
                live = True
                for item in lineage:
                    try:
                        source = self._source(item["source_id"])
                    except FileMemError:
                        live = False
                        break
                    path = Path(item["path"])
                    info = safe_stat(path)
                    catalog = self.store.db.execute(
                        "SELECT metadata FROM file_catalog WHERE source_id=? AND path=?",
                        (item["source_id"], str(path)),
                    ).fetchone()
                    if (
                        info is None
                        or not self._allowed(path, source)
                        or catalog is None
                        or tuple(json.loads(catalog["metadata"])["signature"]) != identity(info)
                    ):
                        live = False
                        break
                if live:
                    visible.append(memory)
                elif lineage:
                    self.store.db.execute(
                        "UPDATE memories SET active=0, text='' WHERE id=?", (memory["id"],)
                    )
                    invalidated = True
            if invalidated:
                self._changed()
            return visible

    def forget(self, memory_id: str):
        with self.lock, self.store.db:
            derivation = self.store.db.execute(
                "SELECT d.derivation FROM memory_derivations d WHERE d.memory_id=?",
                (memory_id,),
            ).fetchone()
            changed = self.store.db.execute(
                "UPDATE memories SET active=0, text='' WHERE id=?", (memory_id,)
            ).rowcount
            if not changed:
                raise FileMemError("Memory not found.")
            if derivation is not None:
                self.store.db.execute(
                    "INSERT OR IGNORE INTO memory_suppressions VALUES(?, ?)",
                    (derivation["derivation"], datetime.now(timezone.utc).isoformat()),
                )
            self._changed()
        return {
            "id": memory_id,
            "state": "forgotten",
            "note": "Logical deletion, not forensic erasure.",
        }
