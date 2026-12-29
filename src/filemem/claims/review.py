"""Bounded strict-review wire contracts; no authority to publish claims."""

import json

DEFAULT_SEMANTIC_REVIEW_MAX_SECONDS = 300
DEFAULT_SEMANTIC_REVIEW_TIMEOUT_SECONDS = 120


def semantic_review_limits(settings):
    """Trusted managed adaptive-review upper bounds; parent time still wins."""
    return (settings.get("harness.semantic_review_max_seconds", DEFAULT_SEMANTIC_REVIEW_MAX_SECONDS),
            settings.get("harness.semantic_review_timeout_seconds", DEFAULT_SEMANTIC_REVIEW_TIMEOUT_SECONDS))

GAP_CODES = ("none", "subject", "relation", "polarity", "time", "scope", "representation", "missing_evidence", "type")


def response_contract(claims):
    rows = []
    for index, claim in enumerate(claims):
        row = {"index": index, "supported": False, "type_correct": False}
        if claim["claim_type"] == "WORLD":
            row["corpus_independent"] = False
        elif not claim.get("qualification"):
            row["supported_obligation_ids"] = []
        if claim["claim_type"] == "AGGREGATE":
            row["subject_matches_scope"] = False
            if claim.get("referent_check") is not None:
                row["member_referents"] = [
                    {"member_index": member["member_index"], "matches": False,
                     "evidence_id": "", "quote": ""}
                    for member in claim["referent_check"]["members"]
                ]
        rows.append(row)
    return {"complete": False, "claims": rows}


def response_format(claims, *, feedback=False):
    """Constrain generated JSON; local identity and semantic checks still apply."""
    def shape(value, field=None):
        if type(value) is bool:
            return {"type": "boolean"}
        if type(value) is int:
            return {"type": "integer", **({"enum": [value]} if field != "member_index" else {})}
        if isinstance(value, str):
            return {"type": "string"}
        if isinstance(value, list):
            if not value:
                return {"type": "array", "items": {"type": "string"}, "maxItems": 12}
            if field == "member_referents":
                # Members share one schema; identity/order is independently
                # checked locally. Do not duplicate a schema per operand.
                return {"type": "array", "items": shape(value[0]),
                        "minItems": len(value), "maxItems": len(value)}
            return {"type": "array", "items": {"anyOf": [shape(v) for v in value]},
                    "minItems": len(value), "maxItems": len(value)}
        return {"type": "object", "properties": {k: shape(v, k) for k, v in value.items()},
                "required": list(value), "additionalProperties": False}

    schema = shape(response_contract(claims))
    for row, claim in zip(schema["properties"]["claims"]["items"]["anyOf"], claims):
        properties = row["properties"]
        if "supported_obligation_ids" in properties:
            allowed = obligation_ids(claim)
            properties["supported_obligation_ids"] = {
                "type": "array", "maxItems": min(12, len(allowed)),
                "items": {"type": "string", **({"enum": sorted(allowed)} if allowed else {})},
            }
        if feedback:
            properties.update({
                "gap_code": {"type": "string", "enum": list(GAP_CODES)},
                "missing_evidence": {"type": "string", "maxLength": 300}})
            row["required"].extend(["gap_code", "missing_evidence"])
    return {"type": "json_schema", "json_schema": {
        "name": "filemem_support_review", "strict": True,
        "schema": schema,
    }}


def validate_verdict(verdict, claims, *, feedback=False):
    """Accept the existing optional ordinary obligation list, require typed extras."""
    if (not isinstance(verdict, dict) or set(verdict) != {"complete", "claims"}
            or type(verdict["complete"]) is not bool or not isinstance(verdict["claims"], list)
            or len(verdict["claims"]) != len(claims)):
        return "invalid_envelope_or_claim_count"
    for index, (row, claim) in enumerate(zip(verdict["claims"], claims)):
        expected = {"index", "supported", "type_correct"}
        if claim["claim_type"] == "WORLD":
            expected.add("corpus_independent")
        elif claim["claim_type"] == "AGGREGATE":
            expected.update({"subject_matches_scope", "supported_obligation_ids"})
            if claim.get("referent_check") is not None:
                expected.add("member_referents")
        elif isinstance(row, dict) and "supported_obligation_ids" in row and not claim.get("qualification"):
            expected.add("supported_obligation_ids")
        if feedback and isinstance(row, dict) and ("gap_code" in row or "missing_evidence" in row):
            expected.update({"gap_code", "missing_evidence"})
            if (row.get("gap_code") not in GAP_CODES or not isinstance(row.get("missing_evidence"), str)
                    or len(row["missing_evidence"]) > 300):
                return "invalid_gap_feedback"
        if (not isinstance(row, dict) or set(row) != expected
                or type(row.get("index")) is not int or row["index"] != index
                or type(row.get("supported")) is not bool or type(row.get("type_correct")) is not bool):
            return "claim_fields_index_or_boolean"
        for field in ("corpus_independent", "subject_matches_scope"):
            if field in expected and type(row[field]) is not bool:
                return "classification_boolean"
        if "supported_obligation_ids" in expected:
            if not valid_obligation_ids(row["supported_obligation_ids"], claim):
                return "obligation_binding_schema"
    return None


def obligation_ids(claim):
    return {item["id"] for item in claim.get("task_obligations", [])}


def valid_obligation_ids(ids, claim):
    return (isinstance(ids, list) and len(ids) <= 12
            and all(isinstance(value, str) for value in ids)
            and len(set(ids)) == len(ids) and set(ids) <= obligation_ids(claim))


def discard_invalid_ordinary_bindings(verdict, claims, *, feedback):
    """Keep claim judgments only if the rest of the envelope validates."""
    rows = []
    rejected = []
    for index, (row, claim) in enumerate(zip(verdict["claims"], claims)):
        if (isinstance(row, dict) and "supported_obligation_ids" in row
                and claim["claim_type"] not in {"WORLD", "AGGREGATE"}
                and not claim.get("qualification")
                and not valid_obligation_ids(row["supported_obligation_ids"], claim)):
            rejected.append(index)
            row = {**row, "supported_obligation_ids": []}
        rows.append(row)
    repaired = {"complete": False, "claims": rows}
    if rejected and not validate_verdict(repaired, claims, feedback=feedback):
        return repaired, rejected
    return verdict, []


def batches(claims, limit=4):
    """Preserve order; keep the existing 60k payload cap local to each batch."""
    result, current = [], []
    for claim in claims:
        candidate = [*current, claim]
        if current and (len(candidate) > limit or len(json.dumps(candidate, ensure_ascii=False)) > 45000):
            result.append(current)
            current = []
        current.append(claim)
    if current:
        result.append(current)
    return result


MAX_REQUEST_CHARACTERS = 60000


def coverage_context(packet, row):
    """Previously checked wording/obligation scope, never reusable source text."""
    ids = row.get("supported_obligation_ids", [])
    return {"text": packet["text"], "claim_type": packet["claim_type"],
            "supported_obligation_ids": ids,
            "task_obligations": [o for o in packet.get("task_obligations", []) if o["id"] in ids]}


def review_request(question, group, *, policy, catalog, retained, requirements):
    semantic = policy in {"semantic_once", "semantic_adaptive"}
    adaptive = policy == "semantic_adaptive"
    fmt = response_format(group, feedback=adaptive)
    request = {"question": question, "claims": group}
    if semantic:
        request.update(support_policy=policy, response_schema=fmt["json_schema"]["schema"])
        if adaptive:
            request.update(original_requirements=requirements, retained_findings=retained)
    else:
        request["response_contract"] = response_contract(group)
    if catalog:
        refs = {o["observation_ref"] for claim in group for o in claim["observations"]
                if "observation_ref" in o}
        request["observation_catalog"] = {key: value for key, value in catalog.items() if key in refs}
    return request, fmt


def request_characters(request, fmt):
    return len(json.dumps(request, ensure_ascii=False)) + len(json.dumps(fmt, ensure_ascii=False))


def adaptive_batches(claims, build):
    """Whole packets; reserve prior coverage metadata, never truncate evidence.

    An oversized singleton stays its own failed-preflight group. Independent
    siblings can still fit; the caller owns shared model/call/time ceilings.
    """
    groups, current, prior = [], [], []
    for claim in claims:
        candidate = [*current, claim]
        if current and request_characters(*build(candidate, prior)) > MAX_REQUEST_CHARACTERS:
            groups.append(current)
            prior.extend(current)
            current = []
        current.append(claim)
    if current:
        groups.append(current)
    return groups
