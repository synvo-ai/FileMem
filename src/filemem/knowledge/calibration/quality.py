"""Fail-closed quality provenance for new calibration measurements.

Audit receipts are trusted evaluator attestations, not proof of human identity
or semantic truth. Source content and model outputs cannot grant an audit.
"""
from __future__ import annotations

import re

AUDITS = ("reference_audit", "judgment_audit", "family_audit")
STATES = {"passed", "unreviewed", "failed"}


def validate_quality(value, *, record=False):
    fields = {*AUDITS, "coverage", "audit_id"} | ({"family_sha256"} if record else set())
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError("calibration quality provenance is incomplete")
    if (any(not isinstance(value[k], str) or value[k] not in STATES for k in AUDITS)
            or not isinstance(value["coverage"], str) or value["coverage"] not in {"complete", "incomplete"}):
        raise ValueError("invalid calibration quality state")
    for field in (("family_sha256",) if record else ()):
        if not isinstance(value[field], str) or not re.fullmatch(r"[0-9a-f]{64}", value[field]):
            raise ValueError("invalid calibration family digest")
    audit = value["audit_id"]
    if audit is not None and (not isinstance(audit, str) or not re.fullmatch(r"[0-9a-f]{64}", audit)):
        raise ValueError("invalid calibration audit receipt digest")
    if any(value[k] == "passed" for k in AUDITS) and audit is None:
        raise ValueError("passed calibration audits require a receipt digest")
    return value


def quality_passed(value):
    validate_quality(value)
    return all(value[k] == "passed" for k in AUDITS) and value["coverage"] == "complete"
