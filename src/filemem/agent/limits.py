"""Run-wide limits shared by the agent's services."""

MAX_AGENT_LINEAGE_ITEMS = 1024
MAX_TRACE_CONTENT_BYTES = 4 * 1024 * 1024
CONTROL_REVISION_CHECK_INTERVAL_SECONDS = 0.1
# Small application-computed receipts that must stay visible when a large
# result is paged or later compacted to a preview.
APPLICATION_RECEIPT_KEYS = ("count_ledger", "visual_page_sweep")
