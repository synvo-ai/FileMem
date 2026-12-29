"""Explicit trusted built-ins. Configuration never names Python imports."""

from pathlib import Path

from filemem.errors import FileMemError
from filemem.knowledge.policy.policies import (
    AssertionMemory,
    DiverseLexicalRetrieval,
    EvidenceContext,
    LexicalRetrieval,
)

POLICY_DEFAULTS = {
    # Diverse rank is the production default: a top-k result should expose
    # multiple candidate documents instead of spending the whole budget on one
    # document's adjacent chunks.  `baseline.lexical` remains available for
    # comparison and compatibility.
    "knowledge.retrieval_policy": "baseline.lexical_diverse",
    "knowledge.memory_policy": "baseline.assertion",
    "knowledge.context_policy": "baseline.evidence_budget",
    "knowledge.candidate_limit": 40,
    "knowledge.evidence_chars": 18000,
    # Serialized request characters before stored tool results are compacted
    # to previews (oldest first). Characters, not tokens; not a window check.
    # A much lower limit can compact fresh document reads before the model
    # sees them.
    "knowledge.step_context_chars": 200000,
    # Explicit research-only calibration profile. Empty path preserves the
    # conservative handwritten table; the application validates the profile
    # tuple and artifact before enabling any empirical lookup.
    "knowledge.certification_registry_path": "",
    # Optional hashed empirical cell registry; empty = none.
    "knowledge.cell_registry_path": "",
    "knowledge.certification_dataset_id": "",
    "knowledge.certification_reference_observer": "",
    "knowledge.certification_reference_version": "",
    "knowledge.certification_judge_id": "",
    "knowledge.certification_judge_version": "",
}

CALIBRATION_PROFILE_KEYS = frozenset({
    "knowledge.certification_dataset_id",
    "knowledge.certification_reference_observer",
    "knowledge.certification_reference_version",
    "knowledge.certification_judge_id",
    "knowledge.certification_judge_version",
})

MANIFESTS = (
    {
        "id": "baseline.lexical",
        "version": "1",
        "kind": "retrieval",
        "description": "SQLite BM25 lexical ranking; lower scores rank first.",
    },
    {
        "id": "baseline.lexical_diverse",
        "version": "1",
        "kind": "retrieval",
        "description": "Document round-robin over BM25 candidates; list order is final rank.",
    },
    {
        "id": "baseline.assertion",
        "version": "1",
        "kind": "memory",
        "description": "Explicit owner assertions only; no automatic extraction.",
    },
    {
        "id": "baseline.evidence_budget",
        "version": "2",
        "kind": "context",
        "description": "Stable instructions and native history; current evidence within a character budget (not tokens).",
    },
)


def validate_setting(key, value):
    if key in {"knowledge.certification_registry_path", "knowledge.cell_registry_path"}:
        if not isinstance(value, str) or len(value) > 4096:
            raise FileMemError("Registry path must be an absolute path or empty.")
        if value and not Path(value).is_absolute():
            raise FileMemError("Registry path must be absolute.")
        return value
    if key in CALIBRATION_PROFILE_KEYS:
        if not isinstance(value, str) or len(value) > 256 or "\x00" in value:
            raise FileMemError("Certification profile identity must be a bounded string.")
        return value
    if key in {"knowledge.candidate_limit", "knowledge.evidence_chars", "knowledge.step_context_chars"}:
        bounds = {"knowledge.candidate_limit": (20, 100), "knowledge.evidence_chars": (1000, 18000),
                  "knowledge.step_context_chars": (40000, 400000)}[key]
        if isinstance(value, str) and value.isascii() and value.isdecimal():
            value = int(value)
        if type(value) is not int or not bounds[0] <= value <= bounds[1]:
            raise FileMemError(
                f"{key} must be an integer from {bounds[0]} to {bounds[1]}."
            )
    else:
        kind = key.removeprefix("knowledge.").removesuffix("_policy")
        if not any(m["kind"] == kind and m["id"] == value for m in MANIFESTS):
            raise FileMemError("Unknown trusted policy. Run filemem policies list.")
    return value


def build_policies(settings):
    values = {
        key: validate_setting(key, settings.get(key, default))
        for key, default in POLICY_DEFAULTS.items()
        if key not in CALIBRATION_PROFILE_KEYS
        and key not in {"knowledge.certification_registry_path", "knowledge.cell_registry_path"}
    }
    retrieval = (
        LexicalRetrieval()
        if values["knowledge.retrieval_policy"] == "baseline.lexical"
        else DiverseLexicalRetrieval(values["knowledge.candidate_limit"])
    )
    from filemem.knowledge.policy.step_context import ResultReferenceContext

    return (
        retrieval,
        AssertionMemory(),
        EvidenceContext(values["knowledge.evidence_chars"]),
        ResultReferenceContext(values["knowledge.step_context_chars"]),
    )
