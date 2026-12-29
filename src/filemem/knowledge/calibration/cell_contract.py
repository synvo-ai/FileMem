"""Identity, thresholds and interval shared by measured reliability cells."""
import hashlib
import json
import math

IDENTITY_FIELDS = (
    "dataset_id", "modality", "resolution", "representation_id", "producer_id",
    "producer_version", "prompt_sha256", "claim_type", "reference_observer",
    "reference_version", "judge_id", "judge_version", "query_contract",
)
LABELS = ("entailed", "contradicted", "undetermined")
THRESHOLDS = {
    "confidence_level": 0.9,
    "interval": "two-sided Wilson",
    "entailment_lcb_min": 0.9,
    "contradiction_ucb_max": 0.1,
    "min_audited_independent_families_per_cell": 50,
}


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


CONTRACT_SHA256 = digest({"identity_fields": list(IDENTITY_FIELDS), "labels": list(LABELS), "thresholds": THRESHOLDS})


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Two-sided Wilson score interval for a proportion."""
    if total <= 0:
        return (0.0, 1.0)
    rate = successes / total
    z2 = z * z
    denominator = 1 + z2 / total
    centre = (rate + z2 / (2 * total)) / denominator
    margin = z * math.sqrt(rate * (1 - rate) / total + z2 / (4 * total * total)) / denominator
    return (max(0.0, centre - margin), min(1.0, centre + margin))
