"""Bounded deterministic navigation state, never evidence or model instructions."""

import copy
import json
import re
from filemem.claims.types import importance, scope_fields

MAX_BYTES = 8192
TEXT_LIMITS = {"id": 64, "claim": 400, "claim_type": 32, "scope": 200, "route": 32, "status": 32}


def validate(value, results):
    """Validate persisted state; legacy sessions may omit it entirely."""
    if value is None:
        return None
    if (not isinstance(value, dict)
            or set(value) != {"schema", "question", "obligations", "available_results",
                              "omitted_obligations", "omitted_results", "text_truncated"}
            or type(value["schema"]) is not int or value["schema"] != 1
            or len(json.dumps(value, ensure_ascii=False).encode()) > MAX_BYTES):
        raise ValueError("Invalid working state")
    if not isinstance(value["question"], str) or len(value["question"]) > 512:
        raise ValueError("Invalid working question")
    if type(value["text_truncated"]) is not bool:
        raise ValueError("Invalid truncation flag")
    for key in ("omitted_obligations", "omitted_results"):
        if type(value[key]) is not int or not 0 <= value[key] <= 100:
            raise ValueError("Invalid omission count")
    for key in ("obligations", "available_results"):
        if not isinstance(value[key], list) or len(value[key]) > 12:
            raise ValueError("Invalid working collection")
    for item in value["obligations"]:
        if (not isinstance(item, dict) or not {*TEXT_LIMITS, "gaps"} <= set(item)
                or set(item) - {*TEXT_LIMITS, "gaps", "weight", "evidence_scope", "requirement_ids"}):
            raise ValueError("Invalid working obligation")
        importance(item.get("weight", 1.0))
        scope_fields(item.get("evidence_scope"))
        ids = item.get("requirement_ids", [])
        if (not isinstance(ids, list) or len(ids) > 12
                or any(not isinstance(i, str) or not re.fullmatch(r"q[1-9][0-9]?", i) for i in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError("Invalid working requirement IDs")
        for key, bound in TEXT_LIMITS.items():
            if not isinstance(item[key], str) or len(item[key]) > bound:
                raise ValueError("Invalid obligation field")
        if (not isinstance(item["gaps"], list) or len(item["gaps"]) > 3
                or any(not isinstance(gap, str) or len(gap) > 200 for gap in item["gaps"])):
            raise ValueError("Invalid working gaps")
    seen = set()
    for item in value["available_results"]:
        if not isinstance(item, dict) or set(item) != {"ref", "tool", "evidence_ids"}:
            raise ValueError("Invalid working ref")
        ref = item["ref"]
        if (not isinstance(ref, str) or not re.fullmatch(r"r[0-9]{4}", ref)
                or ref not in results or ref in seen):
            raise ValueError("Unavailable working ref")
        seen.add(ref)
        record = results[ref]
        if (not isinstance(item["tool"], str) or len(item["tool"]) > 64
                or item["tool"] != record["tool"]
                or not isinstance(item["evidence_ids"], list)
                or len(item["evidence_ids"]) > 8
                or any(not isinstance(eid, str) or len(eid) > 128
                       or eid not in record.get("evidence_ids", []) for eid in item["evidence_ids"])):
            raise ValueError("Invalid working evidence ref")
    return copy.deepcopy(value)


def build(question, obligations, results):
    state = {"schema": 1, "question": question[:512], "obligations": [],
             "available_results": [], "omitted_obligations": max(0, len(obligations) - 12),
             "omitted_results": max(0, len(results) - 12), "text_truncated": len(question) > 512}
    # Prioritize gaps over already-satisfied work. Status is only historical data.
    ordered = sorted(obligations, key=lambda item: item.get("status") == "satisfied")
    for item in ordered[:12]:
        row = {}
        for key, bound in TEXT_LIMITS.items():
            text = item.get(key) or ""
            row[key] = text[:bound]
            state["text_truncated"] |= len(text) > bound
        gaps = [*(item.get("gaps") or []), *(item.get("support_check") or [])]
        row["weight"] = importance(item.get("weight", 1.0))
        row["evidence_scope"] = scope_fields(item.get("evidence_scope"))
        row["requirement_ids"] = list(item.get("requirement_ids", []))
        row["gaps"] = [gap[:200] for gap in gaps[:3]]
        state["text_truncated"] |= len(gaps) > 3 or any(len(gap) > 200 for gap in gaps)
        state["obligations"].append(row)
    for ref, record in list(results.items())[-12:]:
        ids = record.get("evidence_ids", [])
        state["available_results"].append({"ref": ref, "tool": record["tool"], "evidence_ids": ids[:8]})
        state["text_truncated"] |= len(ids) > 8
    while len(json.dumps(state, ensure_ascii=False).encode()) > MAX_BYTES:
        if state["obligations"]:
            state["obligations"].pop()
            state["omitted_obligations"] += 1
        else:
            state["available_results"].pop(0)
            state["omitted_results"] += 1
    return validate(state, results)
