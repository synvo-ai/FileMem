"""Independent filesystem enumeration of a deterministic file-set boundary.

``collect`` derives membership from the local catalog. This module walks the
live permitted filesystem scope of the same specification independently and
classifies every encountered file as ``included``, ``excluded`` (with a
deterministic reason) or ``undetermined`` (with the reason it could not be
decided). Completeness is a property of that ledger, never of a returned page,
top-k result or the collector's own flags:

* a file on disk that the catalog does not know, a stale catalog row, an
  unreadable file, a missing filter value, an ambiguous lexical/semantic filter
  decision or a similar-named neighbor outside the scope stays undetermined;
* every expected member must be supplied exactly once (duplicates, omitted
  members, unsupplied pages and fabricated members are reported);
* the ledger fingerprint binds paths, decisions and live file identities, so a
  new file, a renamed excluded file or a changed excluded file invalidates a
  previously complete boundary even when cited bytes are unchanged.

The ledger is bounded and local-only. It proves completeness relative to the
authorized source scope at check time, not a population or owner total.
Paths denied by policy are skipped without being listed.
"""

import hashlib
import json
import os
import re
import stat
from pathlib import Path, PurePosixPath

MAX_BOUNDARY_ENTRIES = 4096
_SUPPORTED_PREDICATES = {
    "source_id", "extension", "status", "level", "event_kind", "modified_after",
    "modified_before", "text", "text_match", "path_prefix", "path_exact", "reduce",
    "owner_only", "owner_value",
}
_COPY_SUFFIX = re.compile(r"(\s*\(\d+\)|[\s_-]*copy(\s*\d+)?|[\s_-]+(old|bak|backup|new|final))$", re.I)


def _name_key(name):
    stem = PurePosixPath(name).stem
    previous = None
    while previous != stem:
        previous, stem = stem, _COPY_SUFFIX.sub("", stem)
    return re.sub(r"[^0-9a-z]+", "", stem.casefold())


def _member_key(member):
    if not isinstance(member, dict):
        return None
    key = member.get("source_id"), member.get("path")
    return key if all(isinstance(part, str) and part for part in key) else None


def _body_indexed(row, metadata):
    level = metadata.get("level")
    return row["status"] == "ready" and type(level) is int and level >= 2


def enumerate_set_boundary(app, spec, members, *, filter_decisions=None,
                           next_offset=None, cap=MAX_BOUNDARY_ENTRIES):
    """Return a bounded per-file boundary ledger for ``spec`` and ``members``.

    ``members`` is the complete candidate list the caller claims (before any
    ``where`` filter); ``filter_decisions`` are deterministic ``where`` outcomes
    over those candidates. ``next_offset`` is the collector's pagination state.
    """
    from filemem.app.derived.calendar_events import iso_to_ns
    from filemem.files.filesystem_tools import identity, safe_stat

    spec = spec if isinstance(spec, dict) else {}
    reasons = set()
    entries = {}
    duplicates = []
    supplied = {}
    for member in members or []:
        key = _member_key(member)
        if key is None:
            reasons.add("malformed_member")
            continue
        if key in supplied:
            duplicates.append({"source_id": key[0], "path": key[1]})
        supplied[key] = supplied.get(key, 0) + 1
    decisions = None
    if filter_decisions:
        decisions = {}
        for item in filter_decisions:
            key = _member_key(item)
            if key is None or key in decisions:
                reasons.add("malformed_filter_decisions")
                continue
            decisions[key] = item
    unsupported = sorted(key for key, value in spec.items()
                         if key not in _SUPPORTED_PREDICATES and value not in (None, False, ""))
    if unsupported:
        reasons.add("unsupported_predicate")
    if spec.get("event_kind"):
        reasons.add("event_set_not_file_enumerable")
    after_ns = iso_to_ns(spec["modified_after"]) if spec.get("modified_after") else None
    before_ns = iso_to_ns(spec["modified_before"]) if spec.get("modified_before") else None
    if ((spec.get("modified_after") and after_ns is None)
            or (spec.get("modified_before") and before_ns is None)):
        reasons.add("unparseable_predicate")
    extension = spec.get("extension")
    if isinstance(extension, str):
        extension = extension.casefold().lstrip(".")
    text = spec.get("text")
    words = list(dict.fromkeys(re.findall(r"\w+", text, re.UNICODE)))[:32] if isinstance(text, str) else []
    owner_key = str(spec.get("owner_value") or "").strip().lower() if spec.get("owner_only") else ""
    if spec.get("owner_only") and not owner_key:
        reasons.add("owner_guard_unresolved")

    def add(source_id, relative, decision, reason, signature=None):
        key = (source_id, relative)
        if key in entries:
            return
        if len(entries) >= cap:
            reasons.add("enumeration_cap")
            return
        entries[key] = {"source_id": source_id, "path": relative, "decision": decision,
                        "reason": reason, "signature": list(signature) if signature else None}

    with app.lock:
        db = app.store.db
        if spec.get("source_id"):
            try:
                sources = [app._source(spec["source_id"])]
            except Exception:
                sources = []
                reasons.add("source_unavailable")
        else:
            sources = [row for row in app.sources() if row["active"]]
        scopes, neighbors = [], []
        validated = {}
        for source in sources:
            sid = source["id"]
            root = Path(source["root"])
            if not app._allowed(root, source):
                reasons.add("source_unavailable")
                continue
            exact = None
            if root.is_file():
                scope_dir, recursive = root.parent, False
            elif spec.get("path_exact"):
                exact = root.joinpath(*PurePosixPath(spec["path_exact"]).parts)
                scope_dir, recursive = exact.parent, False
            elif spec.get("path_prefix"):
                scope_dir, recursive = root.joinpath(*PurePosixPath(spec["path_prefix"]).parts), True
            else:
                scope_dir, recursive = root, True
            scopes.append({"source_id": sid, "recursive": recursive, "directory": (
                "." if root.is_file() or scope_dir == root else scope_dir.relative_to(root).as_posix())})
            files = []
            if root.is_file():
                files.append(root)
            elif scope_dir.is_dir() and not scope_dir.is_symlink():
                if recursive:
                    for directory, dirs, names in os.walk(scope_dir, followlinks=False):
                        dirs[:] = sorted(d for d in dirs if app._allowed(Path(directory) / d, source))
                        files.extend(Path(directory) / name for name in sorted(names))
                        if len(files) > cap:
                            reasons.add("enumeration_cap")
                            break
                else:
                    files.extend(sorted(child for child in scope_dir.iterdir() if not child.is_dir()
                                        or child.is_symlink()))
            else:
                reasons.add("scope_unavailable")
            # Neighbor check: the parent of a directory scope, non-recursively.
            neighbor_files = []
            if recursive and scope_dir != root and scope_dir.parent.is_dir():
                neighbor = scope_dir.parent
                neighbors.append({"source_id": sid, "directory": (
                    "." if neighbor == root else neighbor.relative_to(root).as_posix())})
                neighbor_files = sorted(child for child in neighbor.iterdir()
                                        if not child.is_dir() or child.is_symlink())
            seen = set()

            def classify(path, in_scope):
                if not app._allowed(path, source):
                    return  # Policy-excluded: never listed or disclosed.
                relative = path.relative_to(root).as_posix()
                seen.add(str(path))
                try:
                    info = os.lstat(path)
                except OSError:
                    add(sid, relative, "undetermined", "file_unavailable")
                    return
                if stat.S_ISLNK(info.st_mode):
                    add(sid, relative, "excluded", "symlink_not_followed")
                    return
                if not stat.S_ISREG(info.st_mode):
                    add(sid, relative, "excluded", "not_regular_file")
                    return
                try:
                    info = safe_stat(path)
                except OSError:
                    add(sid, relative, "undetermined", "file_unavailable")
                    return
                signature = identity(info)
                if info.st_nlink != 1:
                    add(sid, relative, "excluded", "hardlinked_file_not_indexed", signature)
                    return
                if not in_scope or (exact is not None and path != exact):
                    keys = {_name_key(member_path) for member_sid, member_path in supplied
                            if member_sid == sid}
                    if (sid, relative) in supplied:
                        add(sid, relative, "undetermined", "member_outside_scope", signature)
                    elif _name_key(path.name) and _name_key(path.name) in keys:
                        add(sid, relative, "undetermined", "similar_name_outside_scope", signature)
                    else:
                        add(sid, relative, "excluded", "outside_path_scope", signature)
                    return
                row = db.execute("SELECT metadata, status FROM file_catalog WHERE source_id=? AND path=?",
                                 (sid, str(path))).fetchone()
                if row is None:
                    add(sid, relative, "undetermined", "not_in_catalog", signature)
                    return
                try:
                    metadata = json.loads(row["metadata"])
                except (TypeError, ValueError):
                    add(sid, relative, "undetermined", "catalog_malformed", signature)
                    return
                if tuple(metadata.get("signature", ())) != signature:
                    add(sid, relative, "undetermined", "catalog_stale", signature)
                    return
                if not os.access(path, os.R_OK, effective_ids=True):
                    add(sid, relative, "undetermined", "unreadable", signature)
                    return
                key = (sid, relative)
                reason = None
                if extension is not None and (
                        (metadata.get("extension") or "(none)").casefold().lstrip(".") != extension):
                    reason = "extension_mismatch"
                elif spec.get("status") is not None and row["status"] != spec["status"]:
                    reason = "status_mismatch"
                elif spec.get("level") is not None and metadata.get("level") != spec["level"]:
                    reason = "level_mismatch"
                elif after_ns is not None or before_ns is not None:
                    stamp = metadata.get("mtime_ns")
                    if type(stamp) is not int:
                        add(sid, relative, "undetermined", "missing_value:modified", signature)
                        return
                    if (after_ns is not None and stamp < after_ns) or (
                            before_ns is not None and stamp > before_ns):
                        reason = "modified_out_of_range"
                if reason is None and owner_key:
                    if not app._entity_source_current(source, path, validated):
                        add(sid, relative, "undetermined", "owner_entity_unavailable", signature)
                        return
                    if db.execute("SELECT 1 FROM entities WHERE source_id=? AND path=? AND value=? LIMIT 1",
                                  (sid, str(path), owner_key)).fetchone() is None:
                        reason = "owner_not_matched"
                if reason is None and text is not None and key not in supplied:
                    if not _body_indexed(row, metadata):
                        add(sid, relative, "undetermined", "text_body_unindexed", signature)
                        return
                    hits = [bool(db.execute(
                        "SELECT 1 FROM chunks c JOIN documents d ON d.id=c.document_id "
                        "WHERE d.source_id=? AND d.path=? AND instr(lower(c.text), lower(?))>0 LIMIT 1",
                        (sid, str(path), word)).fetchone()) for word in words]
                    if words and (all(hits) if spec.get("text_match") == "all" else any(hits)):
                        # The lexical index rejected a file containing the term
                        # as a substring: the filter boundary is ambiguous.
                        add(sid, relative, "undetermined", "ambiguous_text_filter", signature)
                        return
                    reason = "text_predicate_not_matched"
                if reason is not None:
                    if key in supplied:
                        add(sid, relative, "undetermined", "member_predicate_mismatch", signature)
                    else:
                        add(sid, relative, "excluded", reason, signature)
                    return
                if key not in supplied:
                    add(sid, relative, "undetermined", "expected_member_not_supplied", signature)
                    return
                if decisions is not None:
                    decision = decisions.get(key)
                    if decision is None:
                        add(sid, relative, "undetermined", "filter_decision_missing", signature)
                    elif decision.get("decision") == "excluded":
                        add(sid, relative, "excluded", "where_predicate_not_matched", signature)
                    elif decision.get("decision") == "selected":
                        add(sid, relative, "included", "predicate_matched", signature)
                    else:
                        details = [item.get("reason") for item in decision.get("reasons") or []
                                   if isinstance(item, dict) and item.get("reason") not in {
                                       "predicate_match", "predicate_not_matched"}]
                        add(sid, relative, "undetermined",
                            "filter:" + (details[0] if details else "undetermined"), signature)
                    return
                add(sid, relative, "included", "predicate_matched", signature)

            for path in files:
                classify(path, True)
            for path in neighbor_files:
                if path.parent == scope_dir:
                    continue
                classify(path, False)
            # Catalog rows inside the scope that the walk did not find.
            query = "SELECT path FROM file_catalog WHERE source_id=?"
            parameters = [sid]
            if exact is not None:
                query += " AND path=?"
                parameters.append(str(exact))
            elif spec.get("path_prefix") and not root.is_file():
                prefix = str(scope_dir).rstrip(os.sep) + os.sep
                query += " AND substr(path,1,?)=?"
                parameters.extend([len(prefix), prefix])
            for row in db.execute(query + " LIMIT ?", [*parameters, cap + 1]):
                path = Path(row["path"])
                if row["path"] in seen or not app._allowed(path, source):
                    continue
                relative = path.relative_to(root).as_posix()
                add(sid, relative, "undetermined", "catalog_row_missing_on_disk")
        for key in supplied:
            if key not in entries:
                add(key[0], key[1], "undetermined", "member_not_enumerated")
    if duplicates:
        reasons.add("duplicate_members")
    if next_offset is not None:
        reasons.add("pagination_incomplete")
    ordered = [entries[key] for key in sorted(entries)]
    counts = {name: sum(entry["decision"] == name for entry in ordered)
              for name in ("included", "excluded", "undetermined")}
    if counts["undetermined"]:
        reasons.add("undetermined_members")
    fingerprint = hashlib.sha256(json.dumps({
        "spec": {key: spec.get(key) for key in sorted(_SUPPORTED_PREDICATES)},
        "entries": [[entry["source_id"], entry["path"], entry["decision"], entry["reason"],
                     entry["signature"]] for entry in ordered],
        "duplicates": duplicates, "reasons": sorted(reasons),
    }, sort_keys=True, default=str).encode()).hexdigest()
    return {
        "version": 1,
        "method": "independent_filesystem_walk",
        "scope": scopes if spec else [],
        "neighbors": neighbors if spec else [],
        "entries": ordered,
        "counts": counts,
        "duplicates": duplicates,
        "pagination": {"members_supplied": len(members or []), "next_offset": next_offset,
                       "complete": next_offset is None},
        "unsupported_predicates": unsupported,
        "complete": not reasons,
        "incomplete_reasons": sorted(reasons),
        "fingerprint": fingerprint,
        "boundary": "live permitted source scope at check time; not a population total",
    }


def included_members(ledger):
    return {(entry["source_id"], entry["path"]) for entry in ledger.get("entries", [])
            if entry.get("decision") == "included"}


def boundary_ledger_summary(ledger, sample=12):
    """Compact model-visible view; the full ledger stays in the run receipt."""
    unresolved = [{"path": entry["path"], "reason": entry["reason"]}
                  for entry in ledger.get("entries", []) if entry["decision"] == "undetermined"]
    return {"complete": ledger.get("complete"), "counts": ledger.get("counts"),
            "incomplete_reasons": ledger.get("incomplete_reasons"),
            "pagination": ledger.get("pagination"),
            "undetermined_sample": unresolved[:sample],
            "undetermined_truncated": len(unresolved) > sample,
            "boundary": ledger.get("boundary")}


def projection_coverage_receipt(app,collected,projected):
    ledger=enumerate_set_boundary(app,collected['spec'],collected['members'],
        filter_decisions=projected.get('filter_decisions'),next_offset=collected.get('next_offset'))
    generation = collected.get("generation")
    generation_current = type(generation) is int and generation == app.store.revision()
    return {'set_id':collected['set_id'],'generation':generation,'generation_current':generation_current,
        'candidate_count':collected.get('count'),'candidate_at_least':collected.get('observed'),
        'selected_on_page':len(projected['rows']),'filter_summary':projected.get('filter_summary'),
        'boundary':boundary_ledger_summary(ledger),'boundary_fingerprint':ledger['fingerprint'],
        '_boundary_entries':ledger['entries'],
        'pagination':{k:collected.get(k) for k in ('offset','next_offset','limit')},
        'text_coverage':collected.get('text_coverage'),'content_complete':projected.get('content_complete'),
        'complete':bool(projected.get('complete') and ledger['complete'] and generation_current),
        'question_scope_verified':False}
