"""Application-owned exact-label aggregate checks, not semantic identity proof."""

import copy
import json
import os
import re
import stat
from decimal import Decimal
from fractions import Fraction
from pathlib import Path


def capture_set_support(run, collected, projected):
    """Freeze complete operator inputs, including excluded content dependencies.

    The boundary is the authorized source scope, checked against the local
    catalog and scoped filesystem enumeration, never a global population.
    Existing lineage and filesystem limits apply to every influential input.
    """
    if run.settings["harness.claim_admissibility"] != "strict":
        return None
    reduction = projected.get("reduction") or {}
    if reduction.get("field") not in {"label_values", "members"}:
        return None
    snapshot = {
        "set_id": projected.get("set_id"), "generation": projected.get("generation"),
        "certificate": projected.get("certificate"),
        "complete": projected.get("complete"),
        "content_complete": projected.get("content_complete"),
        "reduction": reduction, "members": projected.get("row_members"),
        "rows": projected.get("rows"), "fields": projected.get("fields"),
        "labels": projected.get("labels"), "reduce_label": projected.get("reduce_label"),
        "filter_decisions": projected.get("filter_decisions", []),
        "exhaustive": collected.get("exhaustive"),
        "next_offset": collected.get("next_offset"),
        "candidate_members": collected.get("members", []),
        "boundary_live": False,
    }
    certificate = snapshot.get("certificate") or {}
    predicate = certificate.get("predicate") or {}
    if predicate.get("event_kind"):
        return None  # Event identity/count is not file identity/count.
    from filemem.files.filesystem_tools import safe_stat, identity
    from filemem.knowledge.policy.contracts import Evidence
    source_id = predicate.get("source_id")
    sources = ([run.app._source(source_id)] if source_id else
               [run.app._source(row["id"]) for row in run.app.sources() if row["active"]])
    dependencies, body_items = [], []
    needs_body = bool(predicate.get("text") or predicate.get("owner_only") or certificate.get("where"))
    with run.app.lock:
        for source in sources:
            sid = source["id"]
            root = Path(source["root"])
            # A root dependency preserves source disclosure even for an empty set.
            if not run.filesystem.allowed(root, source):
                return None
            query = "SELECT path, metadata, status FROM file_catalog WHERE source_id=?"
            parameters = [sid]
            if predicate.get("path_exact"):
                query += " AND path=?"
                parameters.append(str(root / predicate["path_exact"]))
            elif predicate.get("path_prefix"):
                prefix = str(root / predicate["path_prefix"]).rstrip(os.sep) + os.sep
                query += " AND substr(path,1,?)=?"
                parameters.extend([len(prefix), prefix])
            clauses = ["(" + query.split(" WHERE ", 1)[1] + ")"]
            for neighbor in (certificate.get("set_boundary") or {}).get("neighbor_checks", []):
                prefix = str(root / neighbor["directory"]).rstrip(os.sep) + os.sep
                clauses.append("(source_id=? AND substr(path,1,?)=? AND instr(substr(path,?),?)=0)")
                parameters.extend([sid, len(prefix), prefix, len(prefix) + 1, os.sep])
            query = "SELECT path, metadata, status FROM file_catalog WHERE " + " OR ".join(clauses)
            rows = run.app.store.db.execute(query + " LIMIT 1025", parameters).fetchall()
            if not rows:
                # Empty source counts still disclose and live-check that source.
                dependencies.append((source, root, safe_stat(root)))
            if len(rows) > 1024:
                return None
            for row in rows:
                run.check_control()
                path = Path(row["path"])
                if (not run.filesystem.allowed(path, source)
                        or not os.access(path, os.R_OK, effective_ids=True)):
                    return None
                try:
                    info = safe_stat(path)
                    metadata = json.loads(row["metadata"])
                    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                            or tuple(metadata.get("signature", ())) != identity(info)):
                        return None
                except (OSError, ValueError, TypeError):
                    return None
                dependencies.append((source, path, info))
                candidates = {(m["source_id"], m["path"]) for m in snapshot["candidate_members"]}
                if needs_body and (predicate.get("text") or predicate.get("owner_only")
                                   or (sid, path.relative_to(root).as_posix()) in candidates):
                    # Read canonical indexed inputs, not generated answers or gold.
                    # Retain excluded bodies too; changing one invalidates the set.
                    chunks = run.app.store.db.execute(
                        "SELECT c.id,d.id AS document_id,d.version,d.path,c.start_line,c.end_line,c.text,c.locator "
                        "FROM chunks c JOIN documents d ON d.id=c.document_id "
                        "WHERE d.source_id=? AND d.path=? ORDER BY c.start_line,c.rowid LIMIT 1025",
                        (sid, str(path)),
                    ).fetchall()
                    if len(chunks) > 1024:
                        return None
                    for chunk in chunks:
                        item = Evidence(source_id=sid, **dict(chunk))
                        body_items.append(item)
            if len({(source["id"], str(path)) for source, path, _ in dependencies}
                   | run.filesystem.observations.keys()) > 1024:
                return None
        if len({item.id for item in body_items} | run.lineage.keys()) > 1024:
            return None
        if run.app.store.revision() != snapshot["generation"]:
            return None
        # Independent filesystem enumeration of the same specification. Its
        # ledger, not the collector's flags or a page, decides Complete(S).
        from filemem.files.set_boundary import enumerate_set_boundary
        snapshot["boundary_ledger"] = enumerate_set_boundary(
            run.app, predicate, snapshot["candidate_members"],
            filter_decisions=snapshot["filter_decisions"], next_offset=snapshot["next_offset"])
        run.ledger.record(body_items)
        snapshot["boundary_body_ids"] = sorted({item.id for item in body_items})
        for source, path, info in dependencies:
            run.filesystem.observe(source, path, info)
        snapshot["boundary_dependencies"] = [
            [source["id"], str(path), list(identity(info))] for source, path, info in dependencies
        ]
        snapshot["boundary_live"] = True
    if len(json.dumps(snapshot).encode()) > 1_000_000:
        return None
    return copy.deepcopy(snapshot)


def _exact_value(value):
    """Lossless JSON value: integer, terminating decimal text, or fraction text."""
    if value.denominator == 1:
        return value.numerator
    rest, twos, fives = value.denominator, 0, 0
    while rest % 2 == 0:
        rest //= 2
        twos += 1
    while rest % 5 == 0:
        rest //= 5
        fives += 1
    if rest != 1:
        return f"{value.numerator}/{value.denominator}"
    places = max(twos, fives)
    scaled = abs(value.numerator) * 2 ** (places - twos) * 5 ** (places - fives)
    digits = str(scaled).rjust(places + 1, "0")
    return ("-" if value < 0 else "") + digits[:-places] + "." + digits[-places:].rstrip("0")


def record_claim_text(reduction):
    raw = str(reduction["value"])
    if "/" in raw:
        value = raw  # Application-computed exact rational, never model text.
    else:
        value = format(Decimal(raw), "f")
        if "." in value:
            value = value.rstrip("0").rstrip(".")
    unit = reduction.get("unit") or "unitless"
    # A literal field label must never introduce application citation markers.
    label = reduction["label"].translate(str.maketrans({"[": "［", "]": "］"}))
    return (f"For the selected source records in the active permitted local index, {reduction['operation']} of the exact "
            f"source field {label!r} is {value} ({unit}).")


def planned_subject(run, claim, predicate):
    """Plan-bound subject demand, not a verified entity or owner assertion."""
    subjects = {o.get("evidence_scope", {}).get("subject")
                for o in getattr(run, "obligations", [])
                if o.get("claim_type") == "AGGREGATE"
                and (not o.get("set_id") or o.get("set_id") == claim.get("set_id"))
                and isinstance(o.get("evidence_scope"), dict)
                and o["evidence_scope"].get("subject")}
    submitted = claim.get("referent")
    if len(subjects) > 1:
        return {"requested_referent": None, "subject_demand": "ambiguous_plan"}
    requested = next(iter(subjects), None)
    conflict = bool(requested and submitted and not _same_subject(requested, submitted))
    return {"requested_referent": requested or submitted or
            (predicate.get("owner_value") if predicate.get("owner_only") else None),
            "subject_demand": "conflicting_submission" if conflict else
                "planned" if requested else "submitted" if submitted else "record_only"}


def assess_set_claim(run, claim):
    """Consume only a run-owned receipt and live canonical evidence.

    Establish the closed operator result and complete influential-input boundary.
    Actual subject and obligation matching remain separate fallible semantic
    checks; a correct calculation alone never establishes ownership.
    """
    from filemem.app.limits import MAP_LABELED_NUMBER
    from filemem.app.support import reduce_numbers

    def reject(reason):
        return {"status": "unmet", "reasons": [reason], "claim_type": "AGGREGATE",
                "semantic_support": "not_verified"}

    set_id = claim.get("set_id")
    if not isinstance(set_id, str) or not set_id:
        return reject("missing_set_receipt")
    receipt = next((row for row in reversed(run.coverage_receipts)
                    if row.get("set_id") == set_id and not row.get("superseded")), None)
    snapshot = receipt.get("strict_set_support") if receipt else None
    if not isinstance(snapshot, dict):
        return reject("set_support_unavailable")
    run.check(rehash=True)
    if snapshot.get("set_id") != set_id or snapshot.get("generation") != run.app.store.revision():
        return reject("stale_set_generation")
    certificate = snapshot.get("certificate") or {}
    field = certificate.get("field_support") or {}
    reduction = snapshot.get("reduction") or {}
    predicate = certificate.get("predicate") or {}
    # Every influential boundary dependency must remain application owned/live.
    if not snapshot.get("boundary_live"):
        return reject("set_boundary_lineage_unavailable")
    dependencies = snapshot.get("boundary_dependencies")
    if not isinstance(dependencies, list) or not dependencies:
        return reject("set_boundary_lineage_unavailable")
    for source_id, path, signature in dependencies:
        observation = run.filesystem.observations.get((source_id, path))
        if observation is None or list(observation.signature) != signature:
            return reject("set_boundary_lineage_unavailable")
    body_ids = snapshot.get("boundary_body_ids", [])
    if any(item_id not in run.lineage for item_id in body_ids):
        return reject("set_boundary_lineage_unavailable")
    if predicate.get("text") or predicate.get("owner_only") or certificate.get("where"):
        if not body_ids:
            return reject("set_boundary_lineage_unavailable")
        # Replay the deterministic filter against the same live canonical inputs.
        # Flags and model-written selected-member lists are never sufficient.
        replay = run.app.map_extract(set_id, snapshot["fields"], limit=200,
                                     reduce=reduction.get("operation"), labels=snapshot.get("labels"),
                                     where=certificate.get("where") or None,
                                     reduce_label=snapshot.get("reduce_label"))
        if any(replay.get(key) != snapshot.get(key) for key in
               ("rows", "reduction", "filter_decisions")) or replay.get("row_members") != snapshot.get("members"):
            return reject("set_filter_mismatch")
        from filemem.claims.ledger import canonical_evidence
        if any(
                "TEXT-VERBATIM" not in canonical_evidence(run, run.lineage[item_id]).certifies
                for item_id in body_ids):
            return reject("set_filter_not_certified")
    boundary = certificate.get("set_boundary") or {}
    if (snapshot.get("complete") is not True or snapshot.get("content_complete") is not True
            or snapshot.get("exhaustive") is not True or snapshot.get("next_offset") is not None
            or certificate.get("complete") is not True
            or certificate.get("generation") != snapshot["generation"]
            or not isinstance(certificate.get("set_boundary"), dict)
            or boundary.get("exhaustive") is not True or boundary.get("unavailable_rows") != 0
            or certificate.get("unit_lineage_truncated")):
        return reject("set_boundary_incomplete")
    # Complete(S) comes from the independent per-file ledger, re-enumerated
    # now: a new, renamed or changed in-scope/neighbor file invalidates it even
    # when every cited member byte is unchanged.
    from filemem.files.set_boundary import boundary_ledger_summary, enumerate_set_boundary, included_members
    ledger = snapshot.get("boundary_ledger")
    if not isinstance(ledger, dict) or ledger.get("complete") is not True:
        return reject("set_boundary_unresolved")
    recheck = enumerate_set_boundary(
        run.app, predicate, snapshot.get("candidate_members"),
        filter_decisions=snapshot.get("filter_decisions"), next_offset=snapshot.get("next_offset"))
    if recheck["fingerprint"] != ledger.get("fingerprint") or recheck["complete"] is not True:
        return reject("set_boundary_changed")
    if included_members(recheck) != {(m.get("source_id"), m.get("path")) for m in snapshot.get("members") or []}:
        return reject("set_boundary_member_mismatch")
    ledger_view = {**boundary_ledger_summary(recheck), "fingerprint": recheck["fingerprint"]}
    if reduction.get("operation") == "count":
        return _assess_count(run, claim, snapshot, reject, ledger_view)
    if (reduction.get("field") != "label_values" or reduction.get("complete") is not True
            or reduction.get("certifiable") is not True
            or reduction.get("support_status") != "complete_exact_label_projection"
            or reduction.get("set_id") != set_id
            or reduction.get("generation") != snapshot["generation"]
            or reduction.get("operation") not in {"sum", "mean", "min", "max"}
            or field.get("method") != "exact_label_per_member"
            or field.get("complete") is not True
            or field.get("label") != reduction.get("label")):
        return reject("set_field_not_certified")
    members = snapshot.get("members") or []
    rows = snapshot.get("rows") or []
    operands = reduction.get("operands") or []
    if (not 1 <= len(members) <= 200 or len(rows) != len(members)
            or len(operands) != len(members)
            or field.get("expected_members") != len(members)
            or field.get("matched_members") != len(members)
            or reduction.get("denominator") != len(members)
            or reduction.get("sample") != len(members)):
        return reject("set_member_coverage_incomplete")
    if boundary.get("matched_rows") != len(snapshot.get("candidate_members", members)):
        return reject("set_member_coverage_incomplete")
    required = {(m.get("source_id"), m.get("path")) for m in members}
    if len(required) != len(members) or any(not all(key) for key in required):
        return reject("set_member_coverage_incomplete")
    by_operand = {(m.get("source_id"), m.get("path")): m for m in operands}
    if set(by_operand) != required or len(by_operand) != len(operands):
        return reject("set_member_coverage_incomplete")
    values, exact_values = [], []
    operand_items, bindings = {}, []
    for member, row in zip(members, rows):
        key = member["source_id"], member["path"]
        operand = by_operand[key]
        source = run.app._source(key[0])
        exact = [value for value in row.get("label_values", [])
                 if value.get("label") == reduction["label"]]
        if len(exact) != 1:
            return reject("set_field_ambiguous")
        value = exact[0]
        match = MAP_LABELED_NUMBER.fullmatch(str(value.get("value", "")))
        number = operand.get("value")
        literal = match.group("number").replace(",", "") if match else ""
        # Validate the existing projection's conversion, without requiring that
        # a float encode every decimal digit. Only the literal enters exact math.
        projected_number = ((float(literal) if "." in literal else int(literal))
                            if match and len(str(value.get("value", ""))) <= 256 else None)
        if (not operand.get("locator") or not value.get("document_version")
                or not value.get("chunk_id") or not value.get("document_id")):
            return reject("set_operand_unbound")
        if (projected_number is None or type(number) is not type(projected_number)
                or not Decimal(str(number)).is_finite() or number != projected_number
                or operand.get("label") != reduction["label"]
                or operand.get("locator") != value.get("locator")
                or operand.get("unit") != reduction.get("unit")
                or (match.group("currency") or ("%" if match.group("percent") else None))
                    != reduction.get("unit")):
            return reject("set_operand_mismatch")
        supporting = [item for item in run.evidence.values()
                      if item.id == value.get("chunk_id")
                      and item.source_id == key[0] and item.path == str(Path(source['root']) / key[1])
                      and item.document_id == value.get("document_id")
                      and item.version == value.get("document_version")
                      and "TEXT-VERBATIM" in item.certifies
                      and isinstance(value.get("evidence_text"), str)
                      and value["evidence_text"] in item.text]
        if not supporting:
            return reject("set_operand_not_selected")
        for item in supporting:
            dependency = run.lineage.get(item.id)
            if (dependency is None
                    or (dependency.source_id, dependency.document_id, dependency.version,
                        dependency.path, dependency.text) !=
                       (item.source_id, item.document_id, item.version, item.path, item.text)):
                return reject("set_operand_lineage_unavailable")
        from filemem.claims.ledger import canonical_evidence
        supporting = [canonical_evidence(run, item) for item in supporting]
        if not all("TEXT-VERBATIM" in item.certifies for item in supporting):
            return reject("set_operand_not_certified")
        run.app._validate_evidence_batch(supporting)
        operand_items.update((item.id, item) for item in supporting)
        bindings.append({
            "member_index": len(values), "source_id": key[0], "path": key[1],
            "document_id": value["document_id"], "document_version": value["document_version"],
            "evidence_id": value["chunk_id"], "locator": value["locator"],
            "label": reduction["label"], "value_text": str(value["value"]), "value": number,
            "unit": reduction.get("unit"), "subject_status": "unresolved"})
        values.append(number)
        exact_values.append(Fraction(Decimal(literal)))
    if any(item.id not in operand_items for item in claim["items"]):
        return reject("set_citation_not_operand")
    computed = reduce_numbers(values, reduction["operation"])
    if (type(reduction.get("value")) not in (int, float)
            or not Decimal(str(computed)).is_finite()
            or computed != reduction["value"]):
        return reject("set_computation_mismatch")
    # Validate the original projection, then independently derive the published
    # value from source literals. Repeating means remain exact fractions; no
    # float/context rounding is allowed to become an affirmative numeric fact.
    operation = reduction["operation"]
    if operation in {"sum", "mean"}:
        exact = sum(exact_values, Fraction(0))
        if operation == "mean":
            exact /= len(exact_values)
    else:
        exact = (min if operation == "min" else max)(exact_values)
    exact_value = _exact_value(exact)
    return {"status": "record_scoped", "claim_type": "AGGREGATE", "reasons": [],
            "set_id": set_id, "generation": snapshot["generation"],
            "collection_predicate": predicate, "where": certificate.get("where") or [],
            "collection_boundary": boundary, "boundary_ledger": ledger_view,
            "canonical_statement": record_claim_text({**reduction, "value": exact_value}),
            "boundary_scope": "active permitted local index at generation",
            "denominator": len(members),
            "operand_evidence_ids": sorted(operand_items),
            "display_citations": "subset of checked operands; full operand lineage retained",
            "operation": reduction["operation"], "field": reduction["label"],
            "unit": reduction.get("unit"), "computed_value": exact_value,
            "arithmetic": "exact_rational_from_source_literals",
            "computed_exact": {"numerator": str(exact.numerator), "denominator": str(exact.denominator)},
            "projection_value": computed,
            "members": members, "operand_bindings": bindings,
            **planned_subject(run, claim, predicate),
            "referent": "selected_source_records_only", "subject_verified": False,
            "semantic_support": "not_verified"}


def _assess_count(run, claim, snapshot, reject, ledger_view=None):
    reduction = snapshot["reduction"]
    certificate = snapshot["certificate"]
    field = certificate.get("field_support") or {}
    members, rows = snapshot.get("members") or [], snapshot.get("rows") or []
    candidates = snapshot.get("candidate_members") or []
    required = {(m.get("source_id"), m.get("path")) for m in members}
    operands = reduction.get("operands") or []
    if (reduction.get("field") != "members" or reduction.get("complete") is not True
            or field.get("method") != "deterministic_set_filter_count" or field.get("complete") is not True
            or reduction.get("set_id") != snapshot["set_id"]
            or reduction.get("generation") != snapshot["generation"]
            or type(reduction.get("value")) is not int or reduction["value"] != len(members)
            or not 0 <= len(members) <= len(candidates) <= 200
            or len(required) != len(members) or len(rows) != len(members)
            or reduction.get("sample") != len(members)
            or reduction.get("denominator") != len(candidates)
            or (certificate["set_boundary"].get("matched_rows") != len(candidates))
            or len(operands) != len(members)
            or {(m.get("source_id"), m.get("path")) for m in operands} != required):
        return reject("set_member_coverage_incomplete")
    if not certificate.get("where") and required != {(m.get("source_id"), m.get("path")) for m in candidates}:
        return reject("set_member_coverage_incomplete")
    # Optional display references must be real members, not fabricated handles.
    for item in claim.get("items", []):
        if (item.source_id, run._relative(item)) not in required:
            return reject("set_citation_not_operand")
    predicates = {key: value for key, value in (certificate.get("predicate") or {}).items()
                  if key in {"extension", "status", "level", "text", "text_match", "path_prefix", "path_exact", "owner_only", "owner_value"}
                  and value is not None}
    if certificate.get("where"):
        predicates["where"] = certificate["where"]
    display = json.dumps(predicates, ensure_ascii=False, sort_keys=True).translate(
        str.maketrans({"[": "［", "]": "］"}))
    statement = (f"In the active permitted local index, the exact count of selected file records is "
                 f"{len(members)}. Applied filters: {display}. This is not a filesystem-wide or population total.")
    return {"status": "record_scoped", "claim_type": "AGGREGATE", "reasons": [],
            "set_id": snapshot["set_id"], "generation": snapshot["generation"],
            "collection_predicate": certificate.get("predicate") or {},
            "where": certificate.get("where") or [],
            "collection_boundary": certificate["set_boundary"], "boundary_ledger": ledger_view,
            "canonical_statement": statement, "computed_value": len(members),
            "operation": "count", "field": "members", "unit": "records",
            "denominator": len(candidates), "operand_evidence_ids": [item.id for item in claim.get("items", [])],
            "boundary_scope": "active permitted local index at generation", "members": members,
            **planned_subject(run, claim, certificate.get("predicate") or {}),
            "referent": "selected_source_records_only",
            "subject_verified": False, "semantic_support": "not_verified"}


def referent_packet(run, assessment):
    """Located certified inputs for each requested subject; never path inference."""
    requested = assessment.get("requested_referent")
    if not requested:
        return None
    from filemem.claims.ledger import canonical_evidence, locus
    packets = []
    for index, member in enumerate(assessment.get("members", [])):
        candidates = {item.id: item for item in [*run.lineage.values(), *run.evidence.values()]
                      if item.source_id == member["source_id"] and run._relative(item) == member["path"]}
        observations = []
        for item in candidates.values():
            canonical = canonical_evidence(run, item)
            if set(canonical.certifies) & {"REFERENT", "TEXT-VERBATIM"}:
                observations.append({"evidence_id": item.id, "text": canonical.text,
                                     "locus": locus(canonical), "certifies": list(canonical.certifies)})
        packets.append({"member_index": index, **member, "observations": observations})
    return {"requested": requested,
            "owner_assertion": run.settings.get("identity.owner") or None,
            "members": packets,
            "boundary": assessment["boundary_scope"]}


_SUBJECT_LABEL = re.compile(
    r"^\s*(?:subject|owner|account holder|patient|client|customer|belongs to)\s*[:=]\s*(\S.*?)\s*$",
    re.IGNORECASE | re.MULTILINE)


def _tokens(text):
    return re.findall(r"\w+", str(text).casefold())


def _same_subject(value, referent):
    import unicodedata
    a, b = [" ".join(unicodedata.normalize("NFC", str(v)).casefold().split())
            for v in (value, referent)]
    return bool(a) and a == b


def member_subject_status(member, referent):
    """Deterministic, conservative per-member subject guard.

    Only the member's own certified observations count. A subject-bearing label
    that names another subject, or both this and another subject, blocks the
    member; an unlabeled mention is navigation only, never ownership support.
    """
    texts = [str(o.get("text", "")) for o in member.get("observations", [])]
    labeled = [m for text in texts for m in _SUBJECT_LABEL.findall(text)]
    if labeled:
        hits = [_same_subject(value, referent) for value in labeled]
        if all(hits):
            return "labeled_match"
        return "labeled_ambiguous" if any(hits) else "labeled_conflict"
    needle = _tokens(referent)
    for text in texts:
        words = _tokens(text)
        if needle and any(words[i:i + len(needle)] == needle for i in range(len(words))):
            return "mentioned"
    return "unresolved"


def check_referents(packet, verdict):
    """Check every subject judgment's exact certified quote and member identity."""
    if not isinstance(verdict, list) or len(verdict) != len(packet["members"]):
        return False
    # Empty selected records alone cannot prove a semantic subject's absence.
    if not verdict:
        return False
    for index, (member, check) in enumerate(zip(packet["members"], verdict)):
        # A fallible judgment cannot override a deterministic wrong/ambiguous owner.
        if member_subject_status(member, packet["requested"]) != "labeled_match":
            return False
        if (not isinstance(check, dict)
                or set(check) != {"member_index", "matches", "evidence_id", "quote"}
                or type(check["member_index"]) is not int or check["member_index"] != index
                or check["matches"] is not True
                or not isinstance(check["quote"], str) or not check["quote"].strip()
                or len(check["quote"]) > 1000
                or not any(check["evidence_id"] == observation["evidence_id"]
                           and check["quote"] in observation["text"]
                           and member_subject_status({"observations": [{"text": check["quote"]}]},
                                                     packet["requested"]) == "labeled_match"
                           for observation in member["observations"])):
            return False
    return True
