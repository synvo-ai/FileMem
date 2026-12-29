"""Bounded application diagnostics; never evidence or instructions.

No file/query/claim text, identifiers, tool arguments or provider bodies enter
this schema. Absence of a hook is explicitly not evidence a stage was skipped.
"""
import time

LIMIT = 256
STAGES = ('index', 'plan', 'retrieve', 'validate', 'escalate', 'reuse', 'analyze', 'publish')
TOOL_STAGES = {
    **dict.fromkeys(("search", "search_catalog", "find", "ls", "read", "read_file", "recall",
                     "read_document", "read_chunk", "recall_observations",
                     "screen_video_candidates"), "retrieve"),
    **dict.fromkeys(("inspect_image", "inspect_video", "transcribe_audio", "parse_document",
                     "inspect_media", "inspect", "caption_video_sparse", "caption_video_dense",
                     "caption_video_query"), "escalate"),
    **dict.fromkeys(("profile_events", "verify_event_pattern", "collect", "map_extract", "reduce"), "analyze"),
}
OPERATIONS = {
    'plan', 'select', 'validate', 'escalate', 'persist', 'analyze_set', 'publish',
    'search', 'search_catalog', 'find', 'ls', 'read', 'read_file', 'recall',
    'inspect_image', 'inspect_video', 'transcribe_audio', 'parse_document',
    'inspect_media', 'inspect', 'refine_request', 'unknown',
} | set(TOOL_STAGES)
STATUSES = {'started', 'completed', 'failed', 'partial', 'admitted', 'rejected',
            'insufficient', 'answered', 'not_assessed'}
REASONS = {
    'budget_exhausted', 'time_budget_exhausted', 'provider_error', 'provider_timeout',
    'state_changed', 'stale_evidence', 'cancelled', 'permission_denied',
    'invalid_tool', 'invalid_claim_ledger', 'invalid_citations', 'evidence_budget_full',
    'semantic_scope_unverified', 'set_referent_not_verified', 'support_not_verified',
    'type_not_verified', 'review_unavailable', 'support_review_unavailable',
    'verification_budget_exhausted', 'missing_support', 'representation_mismatch',
    'unresolved_obligations', 'deterministic_support_unavailable',
    'submitted_assertion_not_verified', 'other',
}
COUNTS = {'model_steps', 'tool_calls', 'evidence', 'obligations', 'missing',
          'claims', 'gaps', 'members', 'stored', 'round', 'reused', 'review_calls'}


def record(run, stage, status, operation, *, reason_codes=(),
           coverage=None, verifier_mode=None, **counts):
    if stage not in STAGES or status not in STATUSES:
        raise ValueError('Invalid protocol diagnostic stage/status')
    events = run.protocol_events
    states = run.protocol_stage_states
    previous = states.get(stage, {})
    states[stage] = {'status': status, 'events': previous.get('events', 0) + 1}
    if len(events) >= LIMIT:
        run.protocol_events_dropped += 1
        return
    events.append({'stage': stage, 'status': status,
                   'operation': operation if operation in OPERATIONS else 'unknown',
                   **({'coverage': coverage if coverage in {'complete', 'partial'} else 'unknown'}
                      if coverage is not None else {}),
                   **({'verifier_mode': verifier_mode if verifier_mode in {'model', 'deterministic'} else 'unknown'}
                      if verifier_mode is not None else {}),
                   'at_monotonic_ms': round(time.monotonic() * 1000),
                   'at_unix_ms': round(time.time() * 1000),
                   'reason_codes': sorted({code if code in REASONS else 'other'
                                           for code in reason_codes if isinstance(code, str)})[:16],
                   **{k: v for k, v in counts.items()
                      if k in COUNTS and type(v) is int and v >= 0}})


def snapshot(run, *, failure_code=None):
    events = [dict(e) for e in run.protocol_events]
    return {'schema': 'filemem_run_stages_v1', 'authority': 'diagnostic_only',
            'scope': 'current_answer_and_retained_checkpoint_prefix',
            'failure_code': (failure_code if failure_code in REASONS else 'other')
                if failure_code is not None else None,
            'stages': [{'stage': stage, **run.protocol_stage_states.get(stage, {'status': 'not_observed', 'events': 0})}
                       for stage in STAGES],
            'events': events, 'dropped_events': run.protocol_events_dropped,
            'ingestion': 'outside_answer_run_not_observed',
            'publication_mode': ('strict' if run.claim_gate.enabled else 'citation_only'),
            'model_steps': run.calls, 'tool_calls': run.tool_calls}
