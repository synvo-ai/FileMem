"""Deterministic claim certification for indexed evidence.

Each extractor certifies which claim types its located content can support, at a
level of ``certified``, ``indicative`` (only suggestive; needs higher resolution)
or absent (unrelated). The table is hand-written and conservative and covers only
implemented extractors. It is a deterministic contract lookup, not a model
judgment, a confidence score or a calibrated probability.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Literal
from statistics import NormalDist

from filemem.claims.types import CLAIM_TYPES

CERTIFIED = "certified"
INDICATIVE = "indicative"

# extractor -> {claim type: level}. Only genuine, implemented representations are
# listed; an unknown extractor certifies nothing.
_TABLE = {
    "builtin.utf8": {
        "EXIST": CERTIFIED,
        "LOCATE": CERTIFIED,
        "TEXT-VERBATIM": CERTIFIED,
    },
    "builtin.metadata": {
        "EXIST": CERTIFIED,
        "LOCATE": CERTIFIED,
        "META": CERTIFIED,
    },
    "builtin.pdf": {
        "EXIST": CERTIFIED,
        "LOCATE": CERTIFIED,
        "TEXT-VERBATIM": CERTIFIED,
        # A text layer can flatten table structure, so it only suggests.
        "NUMERIC-TABLE": INDICATIVE,
    },
    # docx/pptx/xlsx at R1: native parser tables are
    # rendered as HTML tables and assumed correct, so they certify numbers.
    # This is a deterministic parser assumption, not model calibration.
    "builtin.docx": {
        "EXIST": CERTIFIED,
        "LOCATE": CERTIFIED,
        "TEXT-VERBATIM": CERTIFIED,
        "NUMERIC-TABLE": CERTIFIED,
    },
    "builtin.pptx": {
        "EXIST": CERTIFIED,
        "LOCATE": CERTIFIED,
        "TEXT-VERBATIM": CERTIFIED,
        "NUMERIC-TABLE": CERTIFIED,
    },
    # ics, eml, csv and chat at R1: structured headers/records certify
    # META, TEXT-VERBATIM, EVENT and REFERENT (header/speaker); csv also tables.
    "builtin.eml": {
        "EXIST": CERTIFIED,
        "LOCATE": CERTIFIED,
        "META": CERTIFIED,
        "TEXT-VERBATIM": CERTIFIED,
        "EVENT": CERTIFIED,
        "REFERENT": CERTIFIED,
    },
    "builtin.csv": {
        "EXIST": CERTIFIED,
        "LOCATE": CERTIFIED,
        "META": CERTIFIED,
        "TEXT-VERBATIM": CERTIFIED,
        "NUMERIC-TABLE": CERTIFIED,
        "EVENT": CERTIFIED,
        "REFERENT": CERTIFIED,
    },
    "builtin.xlsx": {
        "EXIST": CERTIFIED,
        "LOCATE": CERTIFIED,
        "TEXT-VERBATIM": CERTIFIED,
        "NUMERIC-TABLE": CERTIFIED,
    },
    "builtin.ics": {
        "EXIST": CERTIFIED,
        "LOCATE": CERTIFIED,
        "META": CERTIFIED,
        "TEXT-VERBATIM": CERTIFIED,
        "EVENT": CERTIFIED,
        "REFERENT": CERTIFIED,
    },
    "builtin.ipynb": {
        "EXIST": CERTIFIED,
        "LOCATE": CERTIFIED,
        "TEXT-VERBATIM": CERTIFIED,
        # Cell code/output text may flatten tables, so it only suggests.
        "NUMERIC-TABLE": INDICATIVE,
    },
    "builtin.checkpoint": {
        "EXIST": CERTIFIED,
        "LOCATE": CERTIFIED,
        "META": CERTIFIED,
    },
    "builtin.silero_asr": {
        "EXIST": CERTIFIED,
        "LOCATE": CERTIFIED,
        # SPEECH is promoted below by a design assumption; no
        # speaker verification or acoustic calibration is supplied.
        "SPEECH": INDICATIVE,
        "ACOUSTIC": INDICATIVE,
    },
    "builtin.image": {
        "EXIST": CERTIFIED,
        "LOCATE": CERTIFIED,
        "META": CERTIFIED,
        # Deterministic header facts do not describe visual content.
        "VISUAL-ATTR": INDICATIVE,
    },
    "builtin.vision": {
        "EXIST": CERTIFIED,
        "LOCATE": CERTIFIED,
        # Model-generated observations only suggest attributes, comparisons and
        # verbatim text; they are not source text.
        "VISUAL-ATTR": INDICATIVE,
        "VISUAL-COMPARE": INDICATIVE,
        "TEXT-VERBATIM": INDICATIVE,
    },
    # On-demand inspection is a higher-fidelity R4 representation than an eager
    # caption, but higher fidelity alone is not empirical calibration. Keep the
    # producers distinct while leaving semantic visual claims indicative.
    "builtin.vision.inspect": {
        "EXIST": CERTIFIED,
        "LOCATE": CERTIFIED,
        "VISUAL-ATTR": INDICATIVE,
        "VISUAL-COMPARE": INDICATIVE,
    },
    "builtin.video": {
        "EXIST": CERTIFIED,
        "LOCATE": CERTIFIED,
        "META": CERTIFIED,
        # Container facts do not describe decoded frames, subtitles or audio.
        "VISUAL-ATTR": INDICATIVE,
    },
}
for _kind in ("mp4", "m4v", "mov", "webm", "mkv"):
    _TABLE.setdefault(f"builtin.{_kind}", dict(_TABLE["builtin.video"]))
for _kind in ("pt", "pth"):
    _TABLE.setdefault(f"builtin.{_kind}", dict(_TABLE["builtin.checkpoint"]))

# Keep portable producer identities distinct; layout and video claims remain
# indicative until producer/claim calibration promotes them.
_TABLE["builtin.fsmeta"] = dict(_TABLE["builtin.metadata"])
_TABLE["builtin.mineru.portable"] = {
    "EXIST": CERTIFIED,
    "LOCATE": CERTIFIED,
    "TEXT-VERBATIM": CERTIFIED,
    "NUMERIC-TABLE": INDICATIVE,
}
_TABLE["builtin.office_r2.mineru"] = dict(_TABLE["builtin.mineru.portable"])
# Design assumption: ASR speech
# transcripts and the MinerU PDF parse are design-assumed certified, like the
# native parsers, without empirical calibration. This is an assumption, not a
# measurement: speaker identity and acoustic properties stay indicative, and
# MinerU on Office documents (office_r2) keeps its existing levels.
_TABLE["builtin.silero_asr"]["SPEECH"] = CERTIFIED
_TABLE["builtin.asr.portable"] = dict(_TABLE["builtin.silero_asr"])
_TABLE["builtin.whisper-tiny"] = dict(_TABLE["builtin.silero_asr"])
_TABLE["builtin.mineru.portable"]["NUMERIC-TABLE"] = CERTIFIED
_TABLE["builtin.vision.portable_video"] = dict(_TABLE["builtin.vision"])
_TABLE["builtin.vision.portable_video.screen"] = dict(_TABLE["builtin.vision"])
_TABLE["builtin.vision.portable_video.query"] = {
    "EXIST": CERTIFIED,
    "LOCATE": CERTIFIED,
    # Query-conditioning and raw frames do not establish calibrated accuracy.
    "VISUAL-ATTR": INDICATIVE,
    "VISUAL-COMPARE": INDICATIVE,
}
_TABLE["builtin.vision.portable_video.dense"] = dict(
    _TABLE["builtin.vision.portable_video"]
)
_TABLE["builtin.vision.video.query"] = dict(_TABLE["builtin.vision.inspect"])
_TABLE["builtin.vision.video.sampled"] = dict(_TABLE["builtin.vision"])
_TABLE["builtin.vision.video.revisit"] = dict(_TABLE["builtin.vision.inspect"])
_TABLE["builtin.pdf.visual.query"] = dict(_TABLE["builtin.vision.inspect"])
_TABLE["builtin.pdf.visual.joint_query"] = dict(_TABLE["builtin.vision.inspect"])

# Share only claim capabilities with legacy parsers; preserve each portable
# producer's identity and version in provenance.
for _portable, _builtin in {
    "portable.pdf": "builtin.pdf",
    "portable.docx": "builtin.docx",
    "portable.pptx": "builtin.pptx",
    "portable.xlsx": "builtin.xlsx",
    "portable.eml": "builtin.eml",
    "portable.ics": "builtin.ics",
    "portable.csv": "builtin.csv",
}.items():
    _TABLE[_portable] = dict(_TABLE[_builtin])


# PDF extractor v4 marks pages whose embedded images were not read as text.
_PAGE_VISUALS = re.compile(r"\[page:(\d+)\]\n\[page visuals: (\d+) embedded image")


def unread_visual_pages(text):
    """Return (page, embedded image count) pairs marked in extracted PDF text."""
    return [(int(page), int(images)) for page, images in _PAGE_VISUALS.findall(text)]


def _wilson(successes, total, z=1.96):
    rate = successes / total
    z2 = z * z
    denominator = 1 + z2 / total
    centre = (rate + z2 / (2 * total)) / denominator
    margin = z * math.sqrt(rate * (1 - rate) / total + z2 / (4 * total * total)) / denominator
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def confidence_z(confidence_level):
    if (isinstance(confidence_level, bool) or not isinstance(confidence_level, (int, float))
            or not math.isfinite(confidence_level) or not 0 < confidence_level < 1):
        raise ValueError("confidence_level must be a finite probability strictly between zero and one")
    probability = (1 + confidence_level) / 2
    if not .5 < probability < 1:
        raise ValueError("confidence_level is outside representable interval bounds")
    return NormalDist().inv_cdf(probability)


def _interval_contract(thresholds, schema):
    """Legacy intervals remain actual 95% with their historical z=1.96."""
    modern = schema == "filemem-certification-calibration/4"
    if not isinstance(thresholds, dict):
        raise ValueError("invalid calibration thresholds")
    if modern:
        confidence = thresholds.get("confidence_level")
        z = confidence_z(confidence)
    else:
        if "confidence_level" in thresholds:
            raise ValueError("legacy confidence cannot be relabelled")
        confidence, z = .95, 1.96
    suffix = "" if modern else "95"
    entailed = thresholds.get(f"p_entailed_lcb{suffix}_min")
    contradicted = thresholds.get(f"p_contradicted_ucb{suffix}_max")
    if (isinstance(entailed, bool) or not isinstance(entailed, (int, float))
            or isinstance(contradicted, bool) or not isinstance(contradicted, (int, float))
            or not 0 < entailed <= 1 or not 0 <= contradicted < 1):
        raise ValueError("invalid calibration thresholds")
    return confidence, z, entailed, contradicted, "ci" if modern else "ci95"


def _calibration_outcome_counts(cell, schema):
    """Recover exact counts; ambiguous legacy rounded fractions fail closed."""
    n = cell.get("n_independent_sources")
    if type(n) is not int or n < 1:
        return None
    labels = ("entailed", "contradicted", "undetermined")
    if schema in {"filemem-certification-calibration/2", "filemem-certification-calibration/3", "filemem-certification-calibration/4"}:
        counts = cell.get("outcome_counts")
        if (not isinstance(counts, dict) or set(counts) != set(labels)
                or any(type(counts[label]) is not int or not 0 <= counts[label] <= n
                       for label in labels)):
            return None
    else:
        # Schema 1 wrote rates at six decimal places, not integer counts.
        # Only accept a uniquely reconstructible count for every outcome.
        counts = {}
        for label in labels:
            rate = cell.get(f"p_{label}")
            if (isinstance(rate, bool) or not isinstance(rate, (int, float))
                    or not 0 <= rate <= 1):
                return None
            low = max(0, math.ceil((rate - 0.0000005) * n - 0.000000001))
            high = min(n, math.floor((rate + 0.0000005) * n + 0.000000001))
            if high - low > 2:
                return None
            candidates = [value for value in range(low, high + 1)
                          if round(value / n, 6) == rate]
            if len(candidates) != 1:
                return None
            counts[label] = candidates[0]
    if sum(counts.values()) != n:
        return None
    return counts


def _valid_calibration_cell(cell, schema="filemem-certification-calibration/1"):
    """Separate valid aggregates from eligibility for a certificate."""
    if not isinstance(cell, dict):
        return False
    from filemem.knowledge.calibration.quality import quality_passed, validate_quality
    quality = cell.get("quality")
    try:
        validate_quality(quality)
    except ValueError:
        return False
    thresholds = cell.get("thresholds")
    n = cell.get("n_independent_sources")
    try:
        _, z, entailed_min, contradicted_max, interval = _interval_contract(thresholds, schema)
    except ValueError:
        return False
    entailed = cell.get(f"p_entailed_{interval}")
    contradicted = cell.get(f"p_contradicted_{interval}")
    minimum = thresholds.get("min_independent_sources") if isinstance(thresholds, dict) else None
    counts = _calibration_outcome_counts(cell, schema)
    if not (
        isinstance(thresholds, dict)
        and type(minimum) is int and minimum >= 1
        and isinstance(entailed_min, (int, float)) and not isinstance(entailed_min, bool)
        and isinstance(contradicted_max, (int, float)) and not isinstance(contradicted_max, bool)
        and 0 < entailed_min <= 1 and 0 <= contradicted_max < 1
        and counts is not None
        and isinstance(entailed, list) and len(entailed) == 2
        and isinstance(contradicted, list) and len(contradicted) == 2
        and all(isinstance(value, (int, float)) and not isinstance(value, bool)
                and 0 <= value <= 1 for value in (*entailed, *contradicted))
        and all(isinstance(cell.get(f"p_{label}"), (int, float))
                and not isinstance(cell[f"p_{label}"], bool)
                and cell[f"p_{label}"] == round(count / n, 6)
                for label, count in counts.items())
    ):
        return False
    exact_entailed = _wilson(counts["entailed"], n, z)
    exact_contradicted = _wilson(counts["contradicted"], n, z)
    if not all(abs(actual - expected) <= 0.000002
               for actual, expected in zip((*entailed, *contradicted),
                                           (*exact_entailed, *exact_contradicted))):
        return False
    level = cell.get("level")
    if level == "certified":
        return (n >= minimum and exact_entailed[0] >= entailed_min
                and exact_contradicted[1] <= contradicted_max
                and (quality is None or quality_passed(quality)))
    if level == "indicative":
        return exact_entailed[0] >= 0.5
    if level == "unrelated":
        return exact_entailed[0] < 0.5
    return False


# A registry may be measured on corpus files that an evaluation later asks about,
# never on its questions, answers or evidence. The overlap must be declared and
# paired with a named amendment; any other overlap fails closed.
OVERLAP_CORPUS_FILES_ONLY = "corpus_files_only"
# Profile sentinel: take the reference observer/version from the unique
# matching registry cell instead of one profile-wide reference.
PER_CELL_REFERENCE = "per-cell"


def _overlap_declared(artifact):
    overlap = artifact.get("evaluation_overlap")
    if overlap is False:
        return True
    amendment = artifact.get("owner_amendment")
    return (overlap == OVERLAP_CORPUS_FILES_ONLY and isinstance(amendment, str)
            and bool(amendment.strip()))


def load_calibration_registry(path):
    """Load a validated offline artifact as an exact-identity runtime overlay.

    The input is trusted operator configuration, never benchmark-run output.
    Invalid or overlapping artifacts fail closed by raising ValueError.
    Valid exploratory cells are retained without acquiring a certificate.
    Callers must still provide every identity field; no producer-name fallback
    is applied.
    """
    try:
        artifact = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("cannot read certification calibration artifact") from exc
    if (not isinstance(artifact, dict)
            or artifact.get("schema") not in {
                "filemem-certification-calibration/1", "filemem-certification-calibration/2",
                "filemem-certification-calibration/3",
                "filemem-certification-calibration/4",
            }
            or artifact.get("runtime_usable") is not False
            or not _overlap_declared(artifact)):
        raise ValueError("unsupported or evaluation-overlapping calibration artifact")
    source_count = artifact.get("calibration_source_count")
    thresholds = artifact.get("thresholds")
    if (type(source_count) is not int or source_count < 1
            or not isinstance(thresholds, dict)
            or type(thresholds.get("min_independent_sources")) is not int
            or thresholds["min_independent_sources"] < 1):
        raise ValueError("calibration artifact lacks valid source counts or thresholds")
    _interval_contract(thresholds, artifact["schema"])
    cells = artifact.get("cells")
    if not isinstance(cells, list) or not cells:
        raise ValueError("calibration artifact has no cells")
    registry = {}
    for cell in cells:
        if not isinstance(cell, dict) or cell.get("claim_type") not in CLAIM_TYPES:
            raise ValueError("calibration artifact contains an invalid cell")
        fields = (
            "dataset_id", "modality", "resolution", "representation_id",
            "producer_id", "producer_version", "prompt_sha256", "claim_type",
            "reference_observer", "reference_version", "judge_id", "judge_version",
        )
        if any(not isinstance(cell.get(field), str) or not cell[field].strip() for field in fields):
            raise ValueError("calibration cell has incomplete identity")
        if not re.fullmatch(r"[0-9a-f]{64}", cell["prompt_sha256"]):
            raise ValueError("calibration cell has invalid prompt hash")
        query_contract = cell.get("query_contract", "query_agnostic")
        if (not isinstance(query_contract, str)
                or not re.fullmatch(r"[a-z][a-z0-9_.:-]{0,127}", query_contract)
                or (artifact["schema"] == "filemem-certification-calibration/1"
                    and query_contract != "query_agnostic")):
            raise ValueError("calibration cell has invalid query contract")
        identity = tuple(cell[field] for field in fields) + (query_contract,)
        if identity in registry:
            raise ValueError("duplicate calibration cell")
        normalized = dict(cell)
        normalized["query_contract"] = query_contract
        normalized["thresholds"] = thresholds
        normalized["_calibration_schema"] = artifact["schema"]
        if (type(normalized.get("n_independent_sources")) is int
                and normalized["n_independent_sources"] > source_count):
            raise ValueError("calibration cell exceeds the artifact's source count")
        if not _valid_calibration_cell(normalized, artifact["schema"]):
            raise ValueError("calibration cell rates, intervals and level are inconsistent")
        if "quality" in normalized:
            from filemem.knowledge.calibration.quality import quality_passed
            if not quality_passed(normalized["quality"]):
                raise ValueError("unaudited or incomplete calibration quality cannot be installed in runtime")
        normalized["outcome_counts"] = _calibration_outcome_counts(normalized, artifact["schema"])
        registry[identity] = normalized
    return registry


def calibration_identity(*, dataset_id, modality, resolution, representation_id,
                         producer_id, producer_version, prompt_sha256, claim_type,
                         reference_observer, reference_version, judge_id, judge_version,
                         query_contract="query_agnostic"):
    """Build exact runtime calibration identity in artifact field order."""
    values = (dataset_id, modality, resolution, representation_id, producer_id,
              producer_version, prompt_sha256, claim_type, reference_observer,
              reference_version, judge_id, judge_version, query_contract)
    if (not isinstance(query_contract, str)
            or not re.fullmatch(r"[a-z][a-z0-9_.:-]{0,127}", query_contract)):
        raise ValueError("calibration identity has invalid query contract")
    if any(not isinstance(value, str) or not value for value in values):
        raise ValueError("calibration identity fields must be non-empty strings")
    return values


@dataclass(frozen=True)
class CalibrationReliability:
    """Descriptive source-level reliability, not per-action success probability.

    The estimand is the fraction of audited independent source families for
    which every sampled reference claim of this type was entailed. Legacy
    artifacts retain their original source sampling contract. It is not
    a factual-support verdict for an individual claim or a calibrated VOI.
    """

    identity: tuple[str, ...]
    estimand: Literal["source_all_sampled_claims_entailed"]
    n_independent_sources: int
    n_entailed: int
    n_contradicted: int
    n_undetermined: int
    p_entailed: float
    p_entailed_ci: tuple[float, float]
    p_contradicted: float
    p_contradicted_ci: tuple[float, float]
    confidence_level: float
    level: Literal["certified", "indicative", "unrelated"]
    meets_sample_floor: bool


def lookup_reliability(
    registry: dict[tuple[str, ...], dict] | None, *, identity: tuple[str, ...],
) -> CalibrationReliability | None:
    """Look up one exact validated cell without handwritten fallback.

    Missing registry/identity returns None. Sample-poor valid cells remain
    descriptive and never acquire a certificate through this API. Rates and
    intervals are recomputed from canonical counts, without display rounding.
    """
    if not isinstance(registry, dict) or not isinstance(identity, tuple):
        return None
    cell = registry.get(identity)
    schema = (cell or {}).get("_calibration_schema", "filemem-certification-calibration/4"
                             if cell and "p_entailed_ci" in cell else "filemem-certification-calibration/2")
    if cell is None or not _valid_calibration_cell(cell, schema):
        return None
    fields = (
        "dataset_id", "modality", "resolution", "representation_id",
        "producer_id", "producer_version", "prompt_sha256", "claim_type",
        "reference_observer", "reference_version", "judge_id", "judge_version",
    )
    context = {field: cell.get(field) for field in fields}
    context["query_contract"] = cell.get("query_contract", "query_agnostic")
    try:
        if calibration_identity(**context) != identity:
            return None
    except (TypeError, ValueError):
        return None
    n = cell["n_independent_sources"]
    counts = cell["outcome_counts"]
    confidence, z, _, _, _ = _interval_contract(cell["thresholds"], schema)
    return CalibrationReliability(
        identity=identity,
        estimand="source_all_sampled_claims_entailed",
        n_independent_sources=n,
        n_entailed=counts["entailed"],
        n_contradicted=counts["contradicted"],
        n_undetermined=counts["undetermined"],
        p_entailed=counts["entailed"] / n,
        p_entailed_ci=_wilson(counts["entailed"], n, z),
        p_contradicted=counts["contradicted"] / n,
        p_contradicted_ci=_wilson(counts["contradicted"], n, z),
        confidence_level=confidence,
        level=cell["level"],
        meets_sample_floor=n >= cell["thresholds"]["min_independent_sources"],
    )


def calibration_material_fingerprint(registry, profile):
    """Digest validated runtime material, independent of path/JSON formatting.

    This is reproducibility metadata, never a capability or permission receipt.
    Applications compute it at explicit load/reload, not on every evidence check.
    """
    cells = []
    if registry is not None:
        for identity in sorted(registry):
            reliability = lookup_reliability(registry, identity=identity)
            if reliability is None:
                raise ValueError("cannot fingerprint invalid calibration material")
            thresholds = registry[identity]["thresholds"]
            cells.append({"reliability": asdict(reliability),
                          **({"quality": registry[identity]["quality"]} if "quality" in registry[identity] else {}),
                          "thresholds": {
                name: thresholds[name] for name in (
                    "min_independent_sources", *(
                        ("confidence_level", "p_entailed_lcb_min", "p_contradicted_ucb_max")
                        if "confidence_level" in thresholds else
                        ("p_entailed_lcb95_min", "p_contradicted_ucb95_max")),
                )
            }})
    payload = {"schema": "filemem-certification-material/1", "profile": profile,
               "mode": "static" if registry is None else "registry",
               "cells": cells, "static_table": _TABLE if registry is None else None}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def levels(extractor, *, calibration=None, identities=None):
    """Return static or explicitly calibrated capabilities.

    With no registry, use the conservative handwritten table. With an explicit
    registry, require exact representation/model/prompt/judge identity and do
    not fall back to producer-name capabilities; R-level alone never promotes.
    """
    if calibration is None:
        return dict(_TABLE.get(extractor, {}))
    # An explicitly selected calibration registry replaces the handwritten
    # classification for this lookup. Missing or mismatched cells are absent;
    # they do not inherit a producer-name certificate.
    result = {}
    if not isinstance(identities, dict):
        return result
    for claim in CLAIM_TYPES:
        context = identities.get(claim)
        if not isinstance(context, dict):
            continue
        try:
            identity = calibration_identity(producer_id=extractor, claim_type=claim, **context)
        except (TypeError, ValueError):
            continue
        cell = calibration.get(identity)
        if cell is None:
            continue
        schema = cell.get("_calibration_schema", "filemem-certification-calibration/4"
                          if "p_entailed_ci" in cell else "filemem-certification-calibration/2")
        if not _valid_calibration_cell(cell, schema):
            continue
        from filemem.knowledge.calibration.quality import quality_passed
        try:
            if not quality_passed(cell.get("quality")):
                continue
        except ValueError:
            continue
        if cell.get("level") == "certified":
            result[claim] = CERTIFIED
        elif cell.get("level") == "indicative":
            result[claim] = INDICATIVE
    return result


def certified(extractor, *, calibration=None, identities=None):
    """Return the sorted claim types an extractor certifies (the certified set)."""
    table = levels(extractor, calibration=calibration, identities=identities)
    return tuple(sorted(claim for claim, level in table.items() if level == CERTIFIED))
