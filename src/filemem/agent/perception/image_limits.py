"""Bounds for inspecting images."""

DEFAULT_IMAGE_INSPECTIONS_PER_RUN = 32
MAX_IMAGE_BATCH_PATHS = 8
# A batch stops at the first image that hits a run-wide budget or a pending set boundary.
IMAGE_BATCH_STOP_CODES = frozenset({
    "budget_exhausted", "vision_inspection_budget", "media_blocked_by_budget",
    "set_coverage_required", "aggregate_search_budget", "escalation_disabled",
})
