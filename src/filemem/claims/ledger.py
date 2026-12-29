"""Claim-ledger wire format, publication texts and evidence identity helpers."""

import copy
import json
import re
from dataclasses import replace
from filemem.errors import FileMemError
from filemem.knowledge.calibration.certification import CLAIM_TYPES, certified


INSUFFICIENT = "Insufficient evidence to answer all parts of this request reliably. No affirmative answer was published."
MAX_CONCLUSION_CHARACTERS = 1500
# Content entailed by the model reviewer. The *_unconfirmed variants were
# routed past a representation/type bookkeeping fault under advisory gates.
UNCONFIRMED_MODEL_SUPPORT = frozenset({
    "model_verified_type_unconfirmed", "model_verified_representation_unconfirmed"})
MODEL_SUPPORT = frozenset({"model_verified", *UNCONFIRMED_MODEL_SUPPORT})
CONCLUSION_PREFIX = "Conclusion (model inference from the cited findings below; not separately verified): "
FINDINGS_HEADING = "Supporting findings:"
PARTIAL_HEADER = "Partial answer — coverage remains incomplete."
UNRESOLVED_HEADER = ("Partial answer — unresolved parts remain; background and unverified "
                     "observations are labelled separately.")
RETAINED_TRAILER = "Additional findings and remaining task coverage have not been verified."
PARTIAL_NOTE = "Note: partial answer — some requested parts or findings were not verified."
UNVERIFIED_DRAFT_PREFIX = (
    "Partial answer — not verified: the strict claim check did not confirm the "
    "model-written draft below; citations show which sources it used.\n\n"
)
# A verifier is a bounded publication check, not the main answering pass.  Do
# not let a stalled local provider consume the entire question deadline.
MAX_VERIFIER_SECONDS = 30
MAX_CLAIM_CHARACTERS = 1000
REVIEW_BUDGET_FAULTS = frozenset({"timeout", "budget_exhausted", "review_allowance_consumed", "context_limit"})


def conclusion_text(value):
    """Validated, label-free conclusion text; "" when absent, None when invalid."""
    if value in (None, ""):
        return ""
    if not isinstance(value, str) or "\x00" in value or len(value) > MAX_CONCLUSION_CHARACTERS:
        return None
    return re.sub(r"\s*\[\d+(?:\s*,\s*\d+)*\]", "", value).strip()

def review_failure_kind(error):
    """Classify review failures without reflecting provider bodies or source text."""
    pending = [error]
    for _ in range(4):
        if not pending:
            break
        current = pending.pop()
        if isinstance(current, TimeoutError):
            return "timeout"
        for candidate in (getattr(current, "__cause__", None), getattr(current, "reason", None)):
            if isinstance(candidate, BaseException):
                pending.append(candidate)
    if isinstance(error, FileMemError):
        return "provider_or_configuration"
    if isinstance(error, OSError):
        return "io_error"
    return "invalid_response"

def locus(item):
    return item.locator or ("metadata" if item.start_line == item.end_line == 0
                            else f"lines:{item.start_line}-{item.end_line}")

def scanned_pdf_pages(run, item):
    """Return page locators whose native R1 text must not certify a quote."""
    if str(item.path).casefold().endswith(".pdf") is False:
        return []
    pages = {int(value) for value in re.findall(r"\[page:(\d+)\]", item.text)}
    native = re.fullmatch(r"page:(\d+)", locus(item))
    if native:
        pages.add(int(native[1]))
    blocked = []
    for page in sorted(pages):
        row = run.app.store.db.execute(
            "SELECT fields FROM evidence_units WHERE document_id=? AND locator=? "
            "ORDER BY ordinal LIMIT 1",
            (item.document_id, f"page:{page}"),
        ).fetchone()
        if row is None:
            continue
        try:
            fields = json.loads(row[0] or "{}")
        except (TypeError, ValueError):
            continue
        scan = fields.get("scan_classification")
        if (isinstance(scan, dict)
                and (scan.get("is_scanned") is True
                     or scan.get("inspection_complete") is False)):
            blocked.append(page)
    return blocked

def evidence_extractor(run, item):
    """Resolve producer provenance without trusting model-supplied labels."""
    if item.id in run.observation_evidence:
        extractor = getattr(run, "observation_extractors", {}).get(item.id, "unknown")
    elif item.id in run.filesystem_evidence:
        extractor = "builtin.utf8" if item.start_line >= 1 else "builtin.metadata"
    else:
        producer = run.app.observation_memory.provenance(item)
        extractor = producer["extractor"] if producer is not None else "unknown"
    return extractor

def canonical_evidence(run, item):
    """Do not trust a policy/model-supplied capability list."""
    extractor = evidence_extractor(run, item)
    if hasattr(run, "app"):
        capabilities = run.app.certification_for(
            item, extractor,
            producer_identity=getattr(run, "observation_identities", {}).get(item.id),
            query_agnostic=(getattr(run, "observation_query_hashes", {}).get(item.id) is None),
        )
    else:
        capabilities = certified(extractor)
    if extractor == "builtin.pdf" and scanned_pdf_pages(run, item):
        capabilities = tuple(
            claim for claim in capabilities if claim != "TEXT-VERBATIM"
        )
    return replace(item, certifies=capabilities)

def strict_json(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate field")
            result[key] = value
        return result
    return json.loads(raw, object_pairs_hook=unique)

def _balanced_objects(raw):
    """Yield balanced {...} substrings, honoring JSON string/escape state."""
    if not isinstance(raw, str):
        return
    depth = 0
    start = None
    in_string = False
    escaped = False
    for index, char in enumerate(raw):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                yield raw[start : index + 1]
                start = None

def ledger_response_format(labels, *, text_labels=None, indicative_text_labels=(), speech_labels=(), semantic_review=False):
    """Provider JSON schema for tools-closed synthesis or its one correction.

    A format constraint only: the parsed object still passes the unchanged
    ``_adapt``/binding/representation/literal/support gates. ``labels`` are the
    current integer evidence labels (bounded); an empty list leaves only the
    insufficient outcome. No source text is placed in the schema.
    """
    labels = sorted({label for label in labels if type(label) is int})[:200]
    reference = {"type": "object", "additionalProperties": False,
                 # No locus: the application resolves it from the label, so the
                 # correction cannot repeat a locus_mismatch.
                 "properties": {"label": {"type": "integer", "enum": labels} if labels else {"type": "integer"}},
                 "required": ["label"]}
    claim = {"type": "object", "additionalProperties": False,
             "properties": {"text": {"type": "string", "minLength": 1, "maxLength": MAX_CLAIM_CHARACTERS},
                            "claim_type": {"type": "string", "enum": list(CLAIM_TYPES)},
                            "evidence": {"type": "array", "items": reference, "maxItems": 12},
                            "quote": {"type": "string", "minLength": 1, "maxLength": 1000},
                            "set_id": {"type": "string", "maxLength": 200},
                            "basis": {"type": "string", "enum": ["parametric"]},
                            "qualification": {"type": "string", "enum": ["indicative"]},
                            "referent": {"type": "string", "maxLength": 200}},
             "required": ["text", "claim_type", "evidence"]}
    # Distinct representation branches constrain format, never grant support.
    # All returned claims still pass canonical capability/live/source checks.
    capable = labels if text_labels is None else sorted(set(text_labels) & set(labels))
    def literal_branch(kinds):
        branch = copy.deepcopy(claim)
        branch["properties"]["claim_type"]["enum"] = kinds
        branch["properties"]["evidence"]["minItems"] = 1
        for key in ("basis", "set_id", "referent", "qualification"):
            branch["properties"].pop(key)
        return branch

    other = literal_branch([kind for kind in CLAIM_TYPES
                            if kind not in {"TEXT-VERBATIM", "SPEECH", "WORLD", "AGGREGATE"}])
    branches = []
    if capable:
        text_claim = literal_branch(["TEXT-VERBATIM"])
        text_claim["properties"]["claim_type"]["enum"] = ["TEXT-VERBATIM"]
        if not semantic_review:
            text_claim["required"].append("quote")
        text_claim["properties"]["evidence"]["minItems"] = 1
        text_claim["properties"]["evidence"]["items"]["properties"]["label"]["enum"] = capable
        branches.append(text_claim)
    speech = sorted(set(speech_labels) & set(labels))
    if speech:
        speech_claim = literal_branch(["SPEECH"])
        speech_claim["properties"]["claim_type"]["enum"] = ["SPEECH"]
        if not semantic_review:
            speech_claim["required"].append("quote")
        speech_claim["properties"]["evidence"]["minItems"] = 1
        speech_claim["properties"]["evidence"]["items"]["properties"]["label"]["enum"] = speech
        branches.append(speech_claim)
    indicative = sorted((set(indicative_text_labels) & set(labels)) - set(capable))
    if indicative:
        qualified = literal_branch(["TEXT-VERBATIM"])
        qualified["properties"]["claim_type"]["enum"] = ["TEXT-VERBATIM"]
        qualified["properties"]["qualification"] = {"type": "string", "enum": ["indicative"]}
        qualified["required"].extend(["quote", "qualification"])
        qualified["properties"]["evidence"].update(minItems=1, maxItems=1)
        qualified["properties"]["evidence"]["items"]["properties"]["label"]["enum"] = indicative
        branches.append(qualified)
    branches.append(other)
    aggregate = copy.deepcopy(claim)
    aggregate["properties"]["claim_type"]["enum"] = ["AGGREGATE"]
    for key in ("basis", "qualification"):
        aggregate["properties"].pop(key)
    branches.append(aggregate)
    world = copy.deepcopy(claim)
    world["properties"]["claim_type"]["enum"] = ["WORLD"]
    for key in ("quote", "set_id", "referent", "qualification"):
        world["properties"].pop(key)
    world["required"].append("basis")
    world["properties"]["evidence"]["maxItems"] = 0
    branches.append(world)
    claim = {"anyOf": branches}
    insufficient = {"type": "object", "additionalProperties": False,
                    "properties": {"outcome": {"type": "string", "enum": ["insufficient"]}},
                    "required": ["outcome"]}
    answered = {"type": "object", "additionalProperties": False,
                "properties": {"outcome": {"type": "string", "enum": ["answered"]},
                               "claims": {"type": "array", "items": claim, "minItems": 1, "maxItems": 12},
                               "conclusion": {"type": "string", "maxLength": MAX_CONCLUSION_CHARACTERS}},
                "required": ["outcome", "claims"]}
    schema = {"anyOf": [answered, insufficient]} if labels else insufficient
    return {"type": "json_schema",
            "json_schema": {"name": "claim_ledger", "strict": True, "schema": schema}}

def json_objects(raw):
    """Yield candidate JSON objects in model text, tolerating prose or fences.

    The object itself is still parsed strictly (duplicate keys rejected); we only
    recover a ledger that a model wrapped in a code fence or explanatory text.
    """
    try:
        value = strict_json(raw)
    except (ValueError, TypeError, RecursionError):
        value = None
    if isinstance(value, dict):
        yield value
    for chunk in _balanced_objects(raw):
        try:
            value = strict_json(chunk)
        except (ValueError, TypeError, RecursionError):
            continue
        if isinstance(value, dict):
            yield value
