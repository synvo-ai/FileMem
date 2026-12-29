"""Refresh live run bindings after a committed same-byte representation write.

This is not permission recovery or source-version replacement. Missing policy
transitions, changed bytes/signatures and unverifiable bindings still fail closed.
"""

from dataclasses import replace
import hashlib
from pathlib import Path

from filemem.errors import FileMemError
from filemem.files.filesystem_tools import identity, safe_stat


def validate_transitions(run, current):
    """Validate only the exact revision chain; callers own content freshness."""
    pending = run._representation_updates
    expected = run.revision
    if run._representation_updates_overflow:
        raise FileMemError("Too many representation changes; start a new run.", "state_changed", 4)
    # A policy, ordinary reindex or other unclassified change leaves a gap.
    # Never accept it merely because a later representation write occurred.
    for update in pending:
        if update["before"] != expected:
            raise FileMemError("State or permissions changed during this run; answer withheld.", "state_changed", 4)
        expected = update["after"]
    if expected != current:
        raise FileMemError("State or permissions changed during this run; answer withheld.", "state_changed", 4)


class ScopedIndexView:
    """Observe unrelated representation writes during one native escalation.

    A write to the target itself is a conflict: never overwrite its concurrent
    observations by forgiving the change. Ordinary indexing does not use this.
    """

    def __init__(self, app, source_id, path):
        self.app, self.target = app, (source_id, str(path))
        self.revision = app.store.revision()
        self._representation_updates = []
        self._representation_updates_overflow = False
        app._run_views.add(self)

    def check(self):
        with self.app.lock:
            current = self.app.store.revision()
            validate_transitions(self, current)
            if any((u["source_id"], u["path"]) == self.target for u in self._representation_updates):
                raise FileMemError("Escalation target was promoted concurrently; retrieve its current representation.",
                                 "state_changed", 4)
            self.accept_own_publication()

    def accept_own_publication(self):
        # Called under the application lock after a checked atomic publication.
        self.revision = self.app.store.revision()
        self._representation_updates.clear()


def refresh(run):
    from filemem.agent.limits import MAX_AGENT_LINEAGE_ITEMS
    from filemem.agent.evidence.file_stamp import stamp
    pending = run._representation_updates
    current = run.app.store.revision()
    validate_transitions(run, current)
    if not pending:
        return

    latest = {(u["source_id"], u["path"]): u for u in pending}
    for (source_id, path), update in latest.items():
        candidates = {**run.lineage, **run.evidence}
        affected = {key: item for key, item in candidates.items()
                    if item.source_id == source_id and item.path == path
                    and key not in run.filesystem_evidence}
        if not affected:
            continue
        source = run.app._source(source_id)
        try:
            info = safe_stat(Path(path))
            valid = (run.app._allowed(Path(path), source)
                     and identity(info) == update["signature"]
                     and run.app._content_hash(Path(path)) == update["version"]
                     and identity(safe_stat(Path(path))) == identity(info))
        except OSError:
            valid = False
        if not valid:
            raise FileMemError("Representation source changed; retrieve current evidence.", "stale_evidence", 4)
        # Filesystem dependencies survive successful retained sessions too.
        # Keep their stat pin even when every old chunk/result was retired;
        # run-local observations additionally retain the byte hash below.
        run.filesystem.observe(source, Path(path), info)
        stale = set()
        for key, item in affected.items():
            original = run.stamps.get(key, run.observation_stamps.get(key))
            if original is None or stamp(path) != original:
                raise FileMemError("An influential source changed before promotion.", "stale_evidence", 4)
            row = run.app.store.db.execute(
                "SELECT c.document_id,d.version,c.text,c.start_line,c.end_line,c.locator "
                "FROM chunks c JOIN documents d ON d.id=c.document_id WHERE c.id=?", (key,),
            ).fetchone()
            if row is not None and tuple(row) == (
                    item.document_id, item.version, item.text, item.start_line, item.end_line, item.locator):
                continue
            # Non-indexed image/query observations retain their own live-source
            # identity; absence from chunks is normal for those observations.
            indexed_document = hashlib.sha256(f"{source_id}{path}".encode()).hexdigest()
            if key not in run.lineage and key in run.observations and item.document_id != indexed_document:
                continue
            stale.add(key)
        if not stale:
            continue
        if (sum(key.startswith("input:") for key in run.observations) + len(stale)
                > MAX_AGENT_LINEAGE_ITEMS):
            raise FileMemError("Retired input dependency budget exhausted.", "budget_exhausted", 1)
        # Keep the FULL influential source dependency, including unselected
        # candidates. It receives no citation label, Cert or content-support role.
        # Old result refs/labels cannot resurrect the retired representation.
        for key in stale:
            item = affected[key]
            dep_id = "input:" + hashlib.sha256(f"{key}\0{update['version']}".encode()).hexdigest()
            dependency = replace(item, id=dep_id, version=update["version"],
                                 start_line=0, end_line=0, certifies=())
            run.observations[dep_id] = dependency
            run.observation_stamps[dep_id] = stamp(path)
        run.ledger.supersede_path(source_id, path, update["version"], stale_ids=stale)

    # Membership and negative/count results depended on the old index boundary,
    # even when none of their selected content units was replaced.
    # A complete R0 path/size/time inventory is invariant under same-byte
    # representation writes. Keep it for resumable candidate screening, never
    # retain text/status/level predicates, native projections or reductions.
    r0_fields = {"path", "size_bytes", "source_created_at", "source_modified_at", "media_type"}
    # Path/directory/extension inventories also keep catalog-identity echoes;
    # status, level and duration can change with a representation write.
    catalog_fields = r0_fields | {"source_id", "kind", "extension", "modified_ns"}

    def catalog_only(receipt):
        return (
            receipt.get("member_refs")
            and not receipt.get("profile_filter_text")
            and not any((receipt.get("scope_filters") or {}).get(key) for key in ("text", "status", "level"))
            and not any(receipt.get(key) for key in ("where", "labels", "reduction", "superseded"))
        )

    def retained(receipt):
        if not catalog_only(receipt):
            return False
        fields = set(receipt.get("fields") or [])
        if receipt.get("exhaustive") is True and receipt.get("next_offset") is None:
            return fields <= r0_fields
        # A paged catalog/path inventory keeps its membership under
        # representation writes (the set is re-derived live from the catalog),
        # so the exact next page stays resumable instead of going stale.
        return (
            type(receipt.get("next_offset")) is int
            and isinstance(receipt.get("set_id"), str)
            and receipt.get("complete") is not True
            and fields <= catalog_fields
        )

    before_followup = run.coverage_followup_required
    run.coverage_receipts[:] = [receipt for receipt in run.coverage_receipts if retained(receipt)]
    kept_paged = {
        receipt["set_id"] for receipt in run.coverage_receipts
        if type(receipt.get("next_offset")) is int
    }
    run.profile_candidate_receipts.clear()
    run.scoped_grep_receipts.clear()
    run._set_cache.clear()
    run.coverage_followup_required = bool(before_followup and kept_paged)
    if not kept_paged:
        run.task_state["pages"] = []
    for obligation in run.obligations:
        if obligation.get("set_id"):
            obligation.update(status="open", support_quote=None)
            obligation.setdefault("gaps", []).append("Index representations changed; rebuild the collection boundary.")
    for record in run.results.values():
        if (
            isinstance(record, dict) and record.get("tool") == "analyze_set"
            and not (isinstance(record.get("payload"), dict)
                     and record["payload"].get("set_id") in kept_paged)
        ):
            record.update(payload={"superseded": True, "message": "Index representations changed; build a fresh set."},
                          evidence=[], evidence_ids=[], filesystem_ids=[], observation_ids=[],
                          observation_extractors={}, superseded=True)
    run.revision = current
    pending.clear()
    run.trace.append({"event": "representation_refresh", "revision": current,
                      "coverage": "prior collection receipts retired; fresh retrieval required"})
